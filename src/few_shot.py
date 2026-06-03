"""
Method 2: Few-Shot Classification
Model : google/flan-t5-base

Changes vs original:
  - Model + tokenizer load wrapped with robust_model_loader()
  - No Unicode chars in log strings
"""
import logging
import random
from typing import Dict, List

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

from src.data_utils    import LABEL_NAMES, get_few_shot_test_subset
from src.evaluation    import run_evaluation
from src.gpu_utils     import get_device, get_peak_gpu_memory_mb, reset_peak_memory, free_gpu_memory, log_gpu_status
from src.network_utils import robust_model_loader

logger             = logging.getLogger(__name__)
MODEL_NAME         = "google/flan-t5-base"
K_VALUES           = [2, 4, 8, 16]
SENSITIVITY_K      = 8
SENSITIVITY_SEEDS  = [42, 123, 999]
FEW_SHOT_EVAL_SIZE = 500


def _build_prompt(query_text, examples, k, seed=42):
    rng     = random.Random(seed)
    sampled = rng.sample(range(len(examples)), min(k, len(examples)))
    header  = (
        "Classify the following news headline into exactly one of these "
        "categories: World, Sports, Business, Science/Technology.\n"
        "Reply with only the category name.\n\n"
    )
    shots = ""
    for idx in sampled:
        ex    = examples[idx]
        shots += f"Text: {ex['text']}\nCategory: {LABEL_NAMES[ex['label']]}\n\n"
    return header + shots + f"Text: {query_text}\nCategory:"


def _make_predict_fn(model, tokenizer, train_data, k, seed=42, device=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def predict(text):
        prompt = _build_prompt(text, train_data, k=k, seed=seed)
        inputs = tokenizer(
            prompt, return_tensors="pt", truncation=True, max_length=512
        ).to(device)
        with torch.no_grad():
            out = model.generate(
                **inputs, max_new_tokens=10, num_beams=1,
                pad_token_id=tokenizer.eos_token_id,
            )
        generated = tokenizer.decode(out[0], skip_special_tokens=True).strip().lower()
        for idx, label in enumerate(LABEL_NAMES):
            if label.lower() in generated:
                return idx
        return -1

    return predict


def run_few_shot(train_data, test_data) -> Dict:
    logger.info("=" * 60)
    logger.info("METHOD 2: Few-Shot Classification")
    logger.info(f"Model: {MODEL_NAME}")
    logger.info("=" * 60)

    device = get_device()
    dtype  = torch.float16 if device.type == "cuda" else torch.float32
    reset_peak_memory()

    # Both loads wrapped: if network drops mid-download, auto-retries
    tokenizer = robust_model_loader(
        lambda: AutoTokenizer.from_pretrained(MODEL_NAME),
        description="flan-t5-base tokenizer",
    )
    model = robust_model_loader(
        lambda: AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME, torch_dtype=dtype).to(device),
        description="flan-t5-base model",
    )
    model.eval()
    log_gpu_status("after few-shot model load")

    eval_subset  = get_few_shot_test_subset(test_data, FEW_SHOT_EVAL_SIZE)
    k_results    = {}

    for k in K_VALUES:
        logger.info(f"  k-sweep: k={k} ...")
        fn      = _make_predict_fn(model, tokenizer, train_data, k=k, seed=42, device=device)
        metrics = run_evaluation(fn, eval_subset, desc=f"few-shot k={k}")
        k_results[f"k_{k}"] = metrics

    peak_mem  = get_peak_gpu_memory_mb()
    sens_accs: List[float] = []

    for seed in SENSITIVITY_SEEDS:
        fn = _make_predict_fn(model, tokenizer, train_data, k=SENSITIVITY_K, seed=seed, device=device)
        m  = run_evaluation(fn, eval_subset, desc=f"sensitivity seed={seed}")
        sens_accs.append(m["accuracy"])

    results = {
        **k_results,
        "peak_gpu_memory_mb": peak_mem,
        "sensitivity_k_8": {
            "accuracy_mean": round(float(np.mean(sens_accs)), 4),
            "accuracy_std":  round(float(np.std(sens_accs)),  4),
        },
    }
    free_gpu_memory(model, tokenizer)
    return results
