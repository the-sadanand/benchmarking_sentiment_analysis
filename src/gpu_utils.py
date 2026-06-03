"""
GPU and memory utilities.

Works on both CUDA (RTX 4060) and CPU-only environments.
All functions degrade gracefully when no GPU is present.
"""
import gc
import logging

import torch

logger = logging.getLogger(__name__)


def get_device() -> torch.device:
    """Return cuda:0 if available, else cpu."""
    if torch.cuda.is_available():
        device = torch.device("cuda:0")
        logger.info(f"Device: GPU — {torch.cuda.get_device_name(0)}")
        vram = torch.cuda.get_device_properties(0).total_memory / 1024**2
        logger.info(f"Total VRAM: {vram:.0f} MB")
    else:
        device = torch.device("cpu")
        logger.info("Device: CPU (no CUDA GPU detected)")
    return device


def reset_peak_memory() -> None:
    """
    Reset PyTorch's peak-memory stats and flush the CUDA allocator cache.
    Call BEFORE an operation you want to measure so earlier activity
    does not inflate the reading.
    No-op when running on CPU.
    """
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()


def get_peak_gpu_memory_mb() -> float:
    """
    Return peak GPU memory (MB) allocated since the last reset, then reset.
    Returns 0.0 on CPU.
    """
    if not torch.cuda.is_available():
        return 0.0
    peak = torch.cuda.max_memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    return round(peak / 1024**2, 2)


def free_gpu_memory(*objects) -> None:
    """
    Delete objects, run GC, and flush the CUDA cache.
    Must be called between methods on an 8 GB card to reclaim VRAM.
    """
    for obj in objects:
        del obj
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    logger.debug("GPU memory freed.")


def log_gpu_status(tag: str = "") -> None:
    """Log current (not peak) GPU memory allocation for spot-checks."""
    if torch.cuda.is_available():
        alloc    = torch.cuda.memory_allocated()  / 1024**2
        reserved = torch.cuda.memory_reserved()   / 1024**2
        logger.info(
            f"[GPU {tag}] Allocated: {alloc:.1f} MB | Reserved: {reserved:.1f} MB"
        )
    else:
        logger.debug(f"[CPU {tag}] No GPU — skipping memory log.")
