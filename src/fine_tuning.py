
# Method 3: Fine-Tuning
# Model : distilbert-base-uncased


import logging
import os
import sys
import time
from typing import Dict

import numpy as np
import torch
import evaluate
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

from src.data_utils    import LABEL_NAMES, NUM_LABELS
from src.gpu_utils     import get_device, get_peak_gpu_memory_mb, reset_peak_memory, free_gpu_memory, log_gpu_status
from src.network_utils import robust_model_loader

logger                = logging.getLogger(__name__)
MODEL_NAME            = "distilbert-base-uncased"
DATA_EFFICIENCY_SIZES = [100, 500, 2000, 10000, 120_000]
_IS_WINDOWS           = sys.platform == "win32"
_NUM_WORKERS          = 0 if _IS_WINDOWS else 4

_acc = evaluate.load("accuracy")
_f1  = evaluate.load("f1")


def _compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": _acc.compute(predictions=preds, references=labels)["accuracy"],
        "f1":       _f1.compute( predictions=preds, references=labels, average="macro")["f1"],
    }


def _tokenize_dataset(tokenizer, dataset):
    def tok_fn(batch):
        return tokenizer(batch["text"], padding="max_length", truncation=True, max_length=128)
    tok = dataset.map(tok_fn, batched=True, batch_size=512)
    tok = tok.rename_column("label", "labels")
    tok.set_format("torch", columns=["input_ids", "attention_mask", "labels"])
    return tok


def _train_and_evaluate(train_subset, test_data, tokenizer, output_subdir, num_epochs=3):
    reset_peak_memory()

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=NUM_LABELS,
        id2label={i: l for i, l in enumerate(LABEL_NAMES)},
        label2id={l: i for i, l in enumerate(LABEL_NAMES)},
    )

    tok_train = _tokenize_dataset(tokenizer, train_subset)
    tok_test  = _tokenize_dataset(tokenizer, test_data)
    train_bs  = min(32, len(train_subset))

    args = TrainingArguments(
        output_dir=os.path.join("results", "finetune", output_subdir),
        num_train_epochs=num_epochs,
        per_device_train_batch_size=train_bs,
        per_device_eval_batch_size=64,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        greater_is_better=True,
        save_total_limit=2,
        fp16=torch.cuda.is_available(),
        dataloader_num_workers=_NUM_WORKERS,
        dataloader_pin_memory=torch.cuda.is_available(),
        weight_decay=0.01,
        warmup_ratio=0.1,
        logging_steps=50,
        report_to="none",
    )

    trainer = Trainer(
        model=model, args=args,
        train_dataset=tok_train, eval_dataset=tok_test,
        compute_metrics=_compute_metrics,
        data_collator=DataCollatorWithPadding(tokenizer),
    )

    t0            = time.perf_counter()
    trainer.train()
    train_time_s  = time.perf_counter() - t0
    peak_train    = get_peak_gpu_memory_mb()
    ev            = trainer.evaluate()

    logger.info(
        f"  [{output_subdir}] n={len(train_subset):,} | "
        f"acc={ev.get('eval_accuracy',0):.4f} | "
        f"{train_time_s/60:.1f} min | peak {peak_train:.0f} MB"
    )
    return {
        "training_time_minutes":       round(train_time_s / 60, 2),
        "peak_training_gpu_memory_mb": peak_train,
        "accuracy":                    round(float(ev.get("eval_accuracy", 0)), 4),
        "macro_f1":                    round(float(ev.get("eval_f1", 0)),       4),
        "trainer":                     trainer,
        "model":                       trainer.model,
    }


def _benchmark_inference_latency(model, tokenizer, test_data, device):
    model.eval()

    sample_200    = test_data.select(range(200))
    latencies_bs1 = []
    for ex in sample_200:
        inp = tokenizer(
            ex["text"], return_tensors="pt",
            padding="max_length", truncation=True, max_length=128,
        ).to(device)
        t0 = time.perf_counter()
        with torch.no_grad():
            _ = model(**inp)
        latencies_bs1.append(time.perf_counter() - t0)
    latencies_bs1 = latencies_bs1[10:]

    BS              = 128
    texts           = [ex["text"] for ex in test_data]
    latencies_bs128 = []
    for i in range(0, len(texts), BS):
        batch = texts[i: i + BS]
        inp   = tokenizer(
            batch, return_tensors="pt",
            padding=True, truncation=True, max_length=128,
        ).to(device)
        t0 = time.perf_counter()
        with torch.no_grad():
            _ = model(**inp)
        latencies_bs128.append((time.perf_counter() - t0) / len(batch))

    arr1   = np.array(latencies_bs1)   * 1000
    arr128 = np.array(latencies_bs128) * 1000
    return {
        "inference_bs_1":   {"median_latency_ms": round(float(np.median(arr1)),4),
                             "p99_latency_ms":    round(float(np.percentile(arr1,99)),4)},
        "inference_bs_128": {"median_latency_ms": round(float(np.median(arr128)),4),
                             "p99_latency_ms":    round(float(np.percentile(arr128,99)),4)},
    }


def run_fine_tuning(train_data, test_data) -> Dict:
    logger.info("=" * 60)
    logger.info("METHOD 3: Fine-Tuning (distilbert-base-uncased)")
    logger.info("=" * 60)

    device = get_device()

    # Tokenizer load wrapped: auto-retries if network drops
    tokenizer = robust_model_loader(
        lambda: AutoTokenizer.from_pretrained(MODEL_NAME),
        description="distilbert tokenizer",
    )

    logger.info("Step 1/3: Full training (120,000 examples, 3 epochs) ...")
    full = _train_and_evaluate(train_data, test_data, tokenizer, "full", 3)
    ft_model = full.pop("model")
    ft_model.to(device)
    ft_model.eval()
    log_gpu_status("after full fine-tune")

    logger.info("Step 2/3: Inference latency benchmark ...")
    lat = _benchmark_inference_latency(ft_model, tokenizer, test_data, device)

    reset_peak_memory()
    sample_texts = [ex["text"] for ex in test_data.select(range(128))]
    inp = tokenizer(
        sample_texts, return_tensors="pt",
        padding=True, truncation=True, max_length=128,
    ).to(device)
    with torch.no_grad():
        _ = ft_model(**inp)
    peak_inf = get_peak_gpu_memory_mb()
    free_gpu_memory(ft_model, full["trainer"])

    logger.info("Step 3/3: Data efficiency experiment ...")
    data_eff = {}
    for n in DATA_EFFICIENCY_SIZES:
        actual_n = min(n, len(train_data))
        subset   = train_data.select(range(actual_n))
        epochs   = 5 if actual_n <= 500 else 3
        result   = _train_and_evaluate(subset, test_data, tokenizer, f"n_{actual_n}", epochs)
        de_model = result.pop("model")
        data_eff[f"n_{actual_n}"] = {"accuracy": result["accuracy"]}
        free_gpu_memory(de_model, result["trainer"])
        logger.info(f"    n={actual_n:>7,} -> accuracy={result['accuracy']:.4f}")

    fine_tuned_results = {
        "training_time_minutes":        full["training_time_minutes"],
        "peak_training_gpu_memory_mb":  full["peak_training_gpu_memory_mb"],
        "evaluation": {
            "accuracy": full["accuracy"],
            "macro_f1": full["macro_f1"],
        },
        **lat,
        "peak_inference_gpu_memory_mb": peak_inf,
        "data_efficiency":              data_eff,
    }
    free_gpu_memory(tokenizer)
    return fine_tuned_results
