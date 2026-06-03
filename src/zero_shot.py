"""
Method 1: Zero-Shot Classification
Model : facebook/bart-large-mnli

Changes vs original:
  - Model load wrapped with robust_model_loader() for auto-retry on network drop
  - No Unicode chars in log strings (Windows cp1252 safe)
  - fp32 fallback on CPU
"""
import gc
import logging
from typing import Dict

import torch
from transformers import pipeline

from src.data_utils    import LABEL_NAMES
from src.evaluation    import run_evaluation
from src.gpu_utils     import get_device, get_peak_gpu_memory_mb, reset_peak_memory, log_gpu_status
from src.network_utils import robust_model_loader

logger    = logging.getLogger(__name__)
MODEL_NAME = "facebook/bart-large-mnli"


def run_zero_shot(test_data) -> Dict:
    logger.info("=" * 60)
    logger.info("METHOD 1: Zero-Shot Classification")
    logger.info(f"Model: {MODEL_NAME}")
    logger.info("=" * 60)

    device    = get_device()
    device_id = 0 if device.type == "cuda" else -1
    dtype     = torch.float16 if device.type == "cuda" else torch.float32

    reset_peak_memory()

    # robust_model_loader retries automatically if network drops mid-download
    classifier = robust_model_loader(
        lambda: pipeline(
            "zero-shot-classification",
            model=MODEL_NAME,
            device=device_id,
            torch_dtype=dtype,
        ),
        description="bart-large-mnli pipeline",
    )
    log_gpu_status("after zero-shot model load")

    def predict_fn(text: str) -> int:
        result = classifier(text, candidate_labels=LABEL_NAMES)
        return LABEL_NAMES.index(result["labels"][0])

    metrics  = run_evaluation(predict_fn, test_data, desc="zero-shot")
    peak_mem = get_peak_gpu_memory_mb()
    results  = {**metrics, "peak_gpu_memory_mb": peak_mem}
    logger.info(f"Zero-shot results: {results}")

    del classifier
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return results
