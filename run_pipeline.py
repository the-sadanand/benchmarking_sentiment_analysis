"""
run_pipeline.py
---------------
Master orchestrator for the NLP benchmark pipeline.

What changed vs original:
  1. hf_transfer enabled BEFORE huggingface_hub initializes
     (must set env var before any HF import)
  2. HF_TOKEN picked up from environment for authenticated downloads
  3. Connectivity check at startup with clear instructions
  4. Network speed logged at startup so you know what to expect
  5. All model loads wrapped with robust_model_loader() for auto-retry
  6. Windows UTF-8 logging fix (no UnicodeEncodeError on cp1252 consoles)

Windows env setup (run ONCE in PowerShell, then restart terminal):
    [System.Environment]::SetEnvironmentVariable("HF_TOKEN", "hf_your_token", "User")
    [System.Environment]::SetEnvironmentVariable("HF_HUB_ENABLE_HF_TRANSFER", "1", "User")
"""

# ============================================================================
# CRITICAL: these env vars MUST be set before ANY huggingface import
# Setting them after import has no effect because HF reads them at init time
# ============================================================================
import os, sys

# Windows: force UTF-8 so Unicode chars in logs don't crash cp1252 consoles
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

# hf_transfer: Rust-based downloader — up to 125 MB/s vs 35 MB/s standard
# Must be set BEFORE huggingface_hub is imported
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")

# UTF-8 stdout reconfigure (Windows cp1252 safety)
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# ============================================================================
# Standard library imports (no HF imports yet)
# ============================================================================
import json
import logging
import multiprocessing
import socket
from pathlib import Path

# ============================================================================
# Now safe to import HuggingFace (env vars are already set above)
# ============================================================================
import torch

# ── Logging setup ─────────────────────────────────────────────────────────────
log_dir = Path("logs")
log_dir.mkdir(exist_ok=True)

def _make_utf8_stream_handler():
    """
    Build a stdout StreamHandler that won't crash on Windows cp1252 consoles.
    Opens stdout with errors='replace' so un-encodable chars become '?'.
    """
    try:
        h = logging.StreamHandler(
            open(sys.stdout.fileno(), mode="w",
                 encoding="utf-8", errors="replace",
                 closefd=False, buffering=1)
        )
    except Exception:
        h = logging.StreamHandler(sys.stdout)
    return h

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s - %(message)s",
    handlers=[
        _make_utf8_stream_handler(),
        logging.FileHandler(log_dir / "pipeline.log", encoding="utf-8"),
    ],
)
logger = logging.getLogger("pipeline")

# Windows multiprocessing guard
if sys.platform == "win32":
    multiprocessing.set_start_method("spawn", force=True)

# ── Project imports ───────────────────────────────────────────────────────────
from src.data_utils    import load_ag_news
from src.network_utils import check_internet, wait_for_internet, get_network_speed_mbps
from src.zero_shot     import run_zero_shot
from src.few_shot      import run_few_shot
from src.fine_tuning   import run_fine_tuning


def _log_startup_info():
    """Log environment, GPU, and network status at pipeline start."""
    logger.info("=" * 65)
    logger.info("NLP Benchmark Pipeline starting")
    logger.info("=" * 65)

    # PyTorch / CUDA
    logger.info(f"PyTorch : {torch.__version__} | CUDA: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        logger.info(f"GPU     : {torch.cuda.get_device_name(0)}")
        vram = torch.cuda.get_device_properties(0).total_memory / 1024**2
        logger.info(f"VRAM    : {vram:.0f} MB")
    else:
        logger.warning("No CUDA GPU - running on CPU (fine-tuning will be slow)")

    # hf_transfer status
    hft = os.environ.get("HF_HUB_ENABLE_HF_TRANSFER", "0")
    logger.info(f"hf_transfer enabled : {hft == '1'}")
    if hft != "1":
        logger.warning(
            "hf_transfer is OFF. Downloads will be slower (~35 MB/s).\n"
            "  To enable: pip install hf-transfer\n"
            "  Then set env var: HF_HUB_ENABLE_HF_TRANSFER=1"
        )

    # HF Token
    token = os.environ.get("HF_TOKEN", "")
    if token:
        logger.info("HF_TOKEN : set (authenticated - higher rate limits)")
    else:
        logger.warning(
            "HF_TOKEN not set. Using unauthenticated requests (lower rate limits).\n"
            "  Get free token at: https://huggingface.co/settings/tokens\n"
            "  Then: set HF_TOKEN=hf_your_token_here"
        )

    # Network speed
    logger.info("Measuring network speed to huggingface.co ...")
    speed = get_network_speed_mbps()
    if speed > 0:
        logger.info(f"Network speed : {speed:.2f} MB/s to huggingface.co")
        if speed < 1.0:
            logger.warning(
                "Network speed < 1 MB/s. Model downloads will take a long time.\n"
                "  Possible causes: WiFi congestion, VPN overhead, ISP throttling\n"
                "  Try: use ethernet cable, disable VPN, use HF_TOKEN"
            )
    else:
        logger.warning(
            "Could not measure network speed (huggingface.co unreachable)."
        )


def _check_and_wait_for_internet():
    """
    Verify internet at startup. If down, wait up to 10 min for it to return.
    Exits the program if internet never comes back.
    """
    if check_internet():
        logger.info("Connectivity check: huggingface.co is reachable [OK]")
        return

    logger.warning(
        "huggingface.co is NOT reachable right now.\n"
        "  Possible causes:\n"
        "    1. WiFi disconnected - check your network icon in system tray\n"
        "    2. DNS failure - try: nslookup huggingface.co in PowerShell\n"
        "    3. VPN blocking HuggingFace - try disabling VPN\n"
        "    4. HuggingFace is temporarily down\n"
        "  Waiting up to 10 minutes for internet to return..."
    )

    came_back = wait_for_internet(max_wait_minutes=10)
    if not came_back:
        logger.error(
            "Internet did not return in 10 minutes. Exiting.\n"
            "Fix your network connection, then re-run the pipeline."
        )
        sys.exit(1)


def validate_results(results: dict) -> bool:
    """Validate every required key from the project contract spec."""
    ok = True

    def _chk(cond, msg):
        nonlocal ok
        if not cond:
            ok = False
            logger.error(f"VALIDATION FAIL: {msg}")

    zs = results.get("zero_shot", {})
    for key in ["accuracy","macro_f1","median_latency_ms",
                "p99_latency_ms","peak_gpu_memory_mb"]:
        _chk(key in zs, f"zero_shot.{key} missing")

    fs = results.get("few_shot", {})
    for k in [2, 4, 8, 16]:
        sub = fs.get(f"k_{k}", {})
        for key in ["accuracy","macro_f1","median_latency_ms","p99_latency_ms"]:
            _chk(key in sub, f"few_shot.k_{k}.{key} missing")
    _chk("peak_gpu_memory_mb" in fs, "few_shot.peak_gpu_memory_mb missing")
    sens = fs.get("sensitivity_k_8", {})
    _chk("accuracy_mean" in sens, "few_shot.sensitivity_k_8.accuracy_mean missing")
    _chk("accuracy_std"  in sens, "few_shot.sensitivity_k_8.accuracy_std missing")

    ft = results.get("fine_tuned", {})
    for key in ["training_time_minutes","peak_training_gpu_memory_mb",
                "peak_inference_gpu_memory_mb"]:
        _chk(key in ft, f"fine_tuned.{key} missing")
    ev = ft.get("evaluation", {})
    for key in ["accuracy","macro_f1"]:
        _chk(key in ev, f"fine_tuned.evaluation.{key} missing")
    for bs in ["inference_bs_1","inference_bs_128"]:
        for lat in ["median_latency_ms","p99_latency_ms"]:
            _chk(lat in ft.get(bs,{}), f"fine_tuned.{bs}.{lat} missing")
    de = ft.get("data_efficiency", {})
    for n in [100, 500, 2000, 10000, 120000]:
        _chk(
            f"n_{n}" in de and "accuracy" in de.get(f"n_{n}", {}),
            f"fine_tuned.data_efficiency.n_{n}.accuracy missing"
        )

    if ok:
        logger.info("VALIDATION: All required keys present [OK]")
    return ok


def main():
    # 1. Log environment / GPU / network status
    _log_startup_info()

    # 2. Block until internet is confirmed reachable
    _check_and_wait_for_internet()

    # 3. Load data (wrapped in network_utils for auto-retry)
    train_data, test_data = load_ag_news()

    # 4. Run methods
    zero_shot_results  = run_zero_shot(test_data)
    few_shot_results   = run_few_shot(train_data, test_data)
    fine_tuned_results = run_fine_tuning(train_data, test_data)

    # 5. Aggregate, validate, write
    results = {
        "zero_shot":  zero_shot_results,
        "few_shot":   few_shot_results,
        "fine_tuned": fine_tuned_results,
    }

    validate_results(results)

    out_dir  = Path("results")
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "results.json"

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    logger.info(f"Results written to {out_path}")
    logger.info("Pipeline complete.")


if __name__ == "__main__":
    main()
