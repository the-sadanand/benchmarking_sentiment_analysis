"""
Data loading and preparation for AG News dataset.

Windows/HuggingFace compatibility notes fixed here:
  - ag_news was moved to 'fancyzhx/ag_news' namespace on HF Hub.
    We try the canonical name first, then the namespaced fallback.
  - HF_HUB_DISABLE_SYMLINKS_WARNING is set to suppress the Windows
    symlink warning (requires Developer Mode or admin on Windows).
"""
import logging
import os
from datasets import load_dataset, Dataset

# Suppress the Windows symlink warning that floods the console
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

logger = logging.getLogger(__name__)

LABEL_NAMES = ["World", "Sports", "Business", "Science/Technology"]
NUM_LABELS = 4

# Fixed test-subset size for few-shot evaluation
FEW_SHOT_EVAL_SIZE = 500

# Ordered list of dataset identifiers to try — first one that works is used.
# The HF Hub moved the legacy 'ag_news' path; 'fancyzhx/ag_news' is the
# current canonical location. We keep both so the code works regardless of
# datasets library version.
_AG_NEWS_IDS = [
    "fancyzhx/ag_news",   # current canonical namespace on HF Hub
    "ag_news",            # legacy name (still works with older datasets versions)
]


def load_ag_news():
    """
    Download AG News from Hugging Face Hub and return train/test splits.

    Tries multiple dataset IDs in order so the code is robust to HF Hub
    namespace changes (e.g. ag_news → fancyzhx/ag_news migration).

    Returns
    -------
    train_data : datasets.Dataset  — 120 000 examples
    test_data  : datasets.Dataset  —   7 600 examples
    """
    last_exc = None
    for dataset_id in _AG_NEWS_IDS:
        try:
            logger.info(f"Loading AG News via '{dataset_id}' ...")
            dataset = load_dataset(dataset_id)
            train_data = dataset["train"]
            test_data  = dataset["test"]
            logger.info(
                f"Loaded '{dataset_id}' — "
                f"train: {len(train_data):,} | test: {len(test_data):,}"
            )
            return train_data, test_data
        except Exception as exc:
            logger.warning(f"'{dataset_id}' failed: {exc}")
            last_exc = exc

    # Both IDs failed — raise a clear error with remediation advice
    raise RuntimeError(
        "Could not load AG News from Hugging Face Hub.\n"
        "Tried: " + ", ".join(_AG_NEWS_IDS) + "\n"
        "Last error: " + str(last_exc) + "\n\n"
        "Remediation options:\n"
        "  1. Check your internet connection.\n"
        "  2. Set HF_TOKEN env variable for authenticated requests:\n"
        "       set HF_TOKEN=your_token_here   (Windows)\n"
        "       export HF_TOKEN=your_token_here (Linux/Mac)\n"
        "  3. Upgrade datasets: pip install -U datasets\n"
    ) from last_exc


def get_few_shot_test_subset(test_data: Dataset, n: int = FEW_SHOT_EVAL_SIZE) -> Dataset:
    """Return a fixed n-example subset of the test set for few-shot evaluation."""
    return test_data.select(range(min(n, len(test_data))))
