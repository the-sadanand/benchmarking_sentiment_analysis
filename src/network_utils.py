
import logging
import socket
import time
import functools
from typing import Callable, Any

import requests

log = logging.getLogger(__name__)

HF_HOST            = "huggingface.co"
HF_PORT            = 443
CONNECT_TIMEOUT_S  = 5      # seconds before declaring a connection attempt failed
MAX_WAIT_MINUTES   = 10     # how long wait_for_internet() will wait before giving up
CHECK_INTERVAL_S   = 5      # how often to re-check during waiting


def check_internet(host: str = HF_HOST,
                   port: int = HF_PORT,
                   timeout: float = CONNECT_TIMEOUT_S) -> bool:
    
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(timeout)
        sock.connect((host, port))
        sock.close()
        return True
    except (socket.timeout, socket.error, OSError):
        return False


def wait_for_internet(max_wait_minutes: float = MAX_WAIT_MINUTES,
                      check_interval_s: float = CHECK_INTERVAL_S) -> bool:

    max_wait_s = max_wait_minutes * 60
    elapsed    = 0.0

    log.warning(
        f"[NETWORK] Internet lost. Waiting up to {max_wait_minutes:.0f} min "
        f"for connection to restore..."
    )
    log.warning(
        "[NETWORK] Check: WiFi connected? Router online? VPN active?"
    )

    while elapsed < max_wait_s:
        time.sleep(check_interval_s)
        elapsed += check_interval_s

        if check_internet():
            mins  = int(elapsed // 60)
            secs  = int(elapsed  % 60)
            log.info(
                f"[NETWORK] Connection restored after {mins}m {secs}s. "
                f"Resuming pipeline."
            )
            return True

        # Progress update every 30 seconds so you know it's still alive
        if int(elapsed) % 30 == 0:
            remaining = max_wait_s - elapsed
            log.warning(
                f"[NETWORK] Still waiting... "
                f"{int(elapsed//60)}m {int(elapsed%60)}s elapsed | "
                f"{int(remaining//60)}m {int(remaining%60)}s remaining"
            )

    log.error(
        f"[NETWORK] Gave up after {max_wait_minutes:.0f} min. "
        f"Internet did not return. Exiting."
    )
    return False


def robust_model_loader(
    load_fn: Callable,
    description: str = "model",
    max_retries: int = 5,
    base_delay_s: float = 5.0,
) -> Any:
  
    # Network-related exception keywords — used to distinguish a download
    # failure from a code bug (we don't want to retry code bugs)
    _NETWORK_KEYWORDS = (
        "connection",
        "timeout",
        "resolve",
        "getaddrinfo",
        "remotedisconnected",
        "connectionreset",
        "connectionrefused",
        "network",
        "ssl",
        "errno 11001",   # Windows: getaddrinfo failed
        "errno 10054",   # Windows: connection reset by peer
        "errno 10061",   # Windows: connection refused
        "maxretry",
        "httpsconnectionpool",
    )

    delay = base_delay_s

    for attempt in range(1, max_retries + 1):
        try:
            log.info(
                f"[NETWORK] Loading {description} "
                f"(attempt {attempt}/{max_retries}) ..."
            )
            result = load_fn()
            if attempt > 1:
                log.info(
                    f"[NETWORK] {description} loaded successfully "
                    f"on attempt {attempt}."
                )
            return result

        except Exception as exc:
            exc_str = str(exc).lower()

            # Check if this looks like a network error
            is_network_error = any(kw in exc_str for kw in _NETWORK_KEYWORDS)

            if not is_network_error:
                # Not a network error — re-raise immediately (don't retry)
                log.error(
                    f"[NETWORK] {description} failed with non-network error: {exc}"
                )
                raise

            # Network error — log and decide what to do
            log.warning(
                f"[NETWORK] {description} download failed (attempt {attempt}/{max_retries}): "
                f"{type(exc).__name__}: {str(exc)[:120]}"
            )

            if attempt == max_retries:
                raise RuntimeError(
                    f"Failed to load {description} after {max_retries} attempts. "
                    f"Last error: {exc}"
                ) from exc

            # Wait for internet to come back before retrying
            internet_back = wait_for_internet()
            if not internet_back:
                raise RuntimeError(
                    f"Internet did not return while loading {description}. "
                    f"Cannot continue."
                )

            # Exponential backoff: wait before the next attempt
            log.info(
                f"[NETWORK] Waiting {delay:.0f}s before retry {attempt + 1} ..."
            )
            time.sleep(delay)
            delay = min(delay * 2, 120)   # cap at 2 minutes


def get_network_speed_mbps(
    test_url: str = "https://huggingface.co/distilbert/distilbert-base-uncased/resolve/main/config.json",
    timeout_s: float = 10.0,
) -> float:
    """
    Download a small file from HuggingFace and measure speed in MB/s.

    Uses the distilbert config.json (~500 bytes) — tiny enough to be instant
    but real enough to measure actual HF CDN throughput to your machine.

    Returns 0.0 if the test fails (network down or timeout).

    How to interpret:
      > 50 MB/s  — excellent (fast broadband + hf_transfer active)
      10-50 MB/s — good (normal broadband)
      1-10 MB/s  — acceptable but slow (congested or throttled)
      < 1 MB/s   — problematic (VPN overhead, WiFi issues, HF throttling)
      0.0        — network is down
    """
    try:
        start    = time.perf_counter()
        response = requests.get(test_url, timeout=timeout_s)
        elapsed  = time.perf_counter() - start
        bytes_dl = len(response.content)
        mbps     = (bytes_dl / elapsed) / (1024 * 1024)
        return round(mbps, 3)
    except Exception:
        return 0.0
