"""
Standardised evaluation loop shared by all three methods.

Measures per-example latency, accuracy, and macro-F1.
Using a single shared function guarantees the numbers are comparable.
"""
import logging
import time
from typing import Callable, Dict, List

import numpy as np
import evaluate

logger = logging.getLogger(__name__)

# Load metrics once at module level — avoids repeated HF Hub network calls
_accuracy_metric = evaluate.load("accuracy")
_f1_metric       = evaluate.load("f1")


def run_evaluation(
    predict_fn: Callable[[str], int],
    dataset,
    desc: str = "",
) -> Dict[str, float]:
    """
    Evaluate predict_fn over every example in dataset.

    Parameters
    ----------
    predict_fn : Callable[[str], int]
        Function that takes a plain text string and returns a label index
        (0-3 for AG News). Return -1 if the output cannot be parsed;
        those examples are excluded from metrics but still contribute
        to latency measurements.
    dataset : HF Dataset
        Must have 'text' (str) and 'label' (int) columns.
    desc : str
        Human-readable label used in progress logging.

    Returns
    -------
    dict with keys: accuracy, macro_f1, median_latency_ms, p99_latency_ms
    """
    predictions: List[int]   = []
    latencies:   List[float] = []
    true_labels: List[int]   = [ex["label"] for ex in dataset]

    total = len(dataset)
    logger.info(f"  [{desc}] Evaluating on {total:,} examples ...")

    for i, example in enumerate(dataset):
        t0   = time.perf_counter()
        pred = predict_fn(example["text"])
        t1   = time.perf_counter()

        latencies.append(t1 - t0)
        predictions.append(pred)

        if (i + 1) % 100 == 0:
            elapsed = sum(latencies)
            avg_ms  = elapsed / (i + 1) * 1000
            logger.info(
                f"  [{desc}] {i+1}/{total} | "
                f"avg latency {avg_ms:.1f} ms/example"
            )

    # ── Filter invalid predictions ─────────────────────────────────────────
    valid_pairs = [
        (p, l) for p, l in zip(predictions, true_labels) if p != -1
    ]
    invalid_cnt = len(predictions) - len(valid_pairs)
    if invalid_cnt:
        pct = 100 * invalid_cnt / len(predictions)
        logger.warning(
            f"  [{desc}] {invalid_cnt}/{len(predictions)} "
            f"({pct:.1f}%) predictions were invalid (-1) — excluded."
        )

    if not valid_pairs:
        logger.error(f"  [{desc}] No valid predictions — returning zeros.")
        return {
            "accuracy":          0.0,
            "macro_f1":          0.0,
            "median_latency_ms": round(float(np.median(latencies)) * 1000, 4),
            "p99_latency_ms":    round(float(np.percentile(latencies, 99)) * 1000, 4),
        }

    preds_clean, labels_clean = zip(*valid_pairs)

    acc = _accuracy_metric.compute(
        predictions=list(preds_clean),
        references =list(labels_clean),
    )["accuracy"]

    f1 = _f1_metric.compute(
        predictions=list(preds_clean),
        references =list(labels_clean),
        average="macro",
    )["f1"]

    result = {
        "accuracy":          round(float(acc), 4),
        "macro_f1":          round(float(f1),  4),
        "median_latency_ms": round(float(np.median(latencies))         * 1000, 4),
        "p99_latency_ms":    round(float(np.percentile(latencies, 99)) * 1000, 4),
    }
    logger.info(f"  [{desc}] Result: {result}")
    return result
