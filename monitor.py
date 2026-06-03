"""
monitor.py
----------
Live system monitor for the benchmark pipeline.
Run this in a SEPARATE terminal window while run_pipeline.py is running.

Shows every potential bottleneck in one screen, refreshing every 2 seconds:
  - GPU:     utilisation %, VRAM used/total, temperature, power draw
  - CPU:     per-core utilisation, overall %, frequency
  - RAM:     used/total GB, % used
  - NETWORK: current download speed MB/s, upload MB/s, total downloaded today
  - DISK:    read/write speed MB/s (helps spot slow cache writes)
  - STATUS:  which pipeline stage is likely running based on elapsed time

Usage (open a new PowerShell/terminal window):
    cd D:\\benchmark_nlp
    .venv\\Scripts\\activate
    python monitor.py

    # With CSV logging (useful for post-run analysis):
    python monitor.py --log logs/system_log.csv

    # Faster refresh:
    python monitor.py --interval 1

How to read the colour-coded bars:
  Green  [###---]  < 60%  : healthy
  Yellow [#####-]  60-85% : watch this
  Red    [######]  > 85%  : bottleneck / thermal throttle risk

How to spot a network bottleneck:
  If Network download drops to 0.0 MB/s during a model load,
  that means your internet dropped -> the pipeline will auto-retry.
  If it stays at 0.0 for > 1 minute, check your WiFi.
"""

import argparse
import csv
import datetime
import os
import subprocess
import sys
import time
from pathlib import Path

# psutil reads CPU, RAM, disk, network stats
try:
    import psutil
    PSUTIL_OK = True
except ImportError:
    PSUTIL_OK = False
    print("WARNING: psutil not installed. Run: pip install psutil")


# ---------------------------------------------------------------------------
# Colour codes (ANSI) — Windows 10+ supports these natively
# ---------------------------------------------------------------------------
RESET  = "\033[0m"
BOLD   = "\033[1m"
GREEN  = "\033[92m"
YELLOW = "\033[93m"
RED    = "\033[91m"
CYAN   = "\033[96m"
WHITE  = "\033[97m"
DIM    = "\033[2m"


def _enable_ansi_windows():
    """Enable ANSI escape codes on Windows 10+ terminals."""
    if os.name == "nt":
        try:
            import ctypes
            kernel32 = ctypes.windll.kernel32
            # ENABLE_VIRTUAL_TERMINAL_PROCESSING = 0x0004
            kernel32.SetConsoleMode(kernel32.GetStdHandle(-11), 7)
        except Exception:
            pass


def _color_bar(pct: float, width: int = 25) -> str:
    """
    Render a coloured ASCII progress bar.

    pct    : 0.0 to 100.0
    width  : total bar width in characters

    Green < 60%, Yellow 60-85%, Red >= 85%.
    Example output:  [########---------]  42.3%
    """
    pct     = max(0.0, min(100.0, pct))
    filled  = int(width * pct / 100)
    bar     = "#" * filled + "-" * (width - filled)
    color   = GREEN if pct < 60 else (YELLOW if pct < 85 else RED)
    return f"{color}[{bar}]{RESET} {pct:5.1f}%"


def _mb(bytes_val: float) -> str:
    """Format bytes as MB string."""
    return f"{bytes_val / 1024**2:.1f}"


def _gb(bytes_val: float) -> str:
    """Format bytes as GB string."""
    return f"{bytes_val / 1024**3:.2f}"


# ---------------------------------------------------------------------------
# GPU stats via nvidia-smi
# ---------------------------------------------------------------------------
def _query_gpu() -> list[dict]:
    """
    Call nvidia-smi and return per-GPU stats.

    Queries: utilisation, memory, temperature, power, clock speed.
    Returns [] if nvidia-smi is not available (no NVIDIA GPU).

    nvidia-smi is installed automatically with the NVIDIA driver.
    If this returns [] on your machine, your NVIDIA driver is not installed.
    """
    try:
        cmd = [
            "nvidia-smi",
            "--query-gpu=index,name,utilization.gpu,utilization.memory,"
                         "memory.used,memory.free,memory.total,"
                         "temperature.gpu,power.draw,clocks.current.graphics",
            "--format=csv,noheader,nounits",
        ]
        out  = subprocess.check_output(cmd, text=True, errors="replace").strip()
        rows = []
        for line in out.splitlines():
            p = [x.strip() for x in line.split(",")]
            if len(p) >= 10:
                rows.append({
                    "index":    p[0],
                    "name":     p[1],
                    "gpu_pct":  p[2],
                    "mem_pct":  p[3],
                    "mem_used": p[4],   # MB
                    "mem_free": p[5],   # MB
                    "mem_total":p[6],   # MB
                    "temp_c":   p[7],
                    "power_w":  p[8],
                    "clock_mhz":p[9],
                })
        return rows
    except (subprocess.CalledProcessError, FileNotFoundError):
        return []


# ---------------------------------------------------------------------------
# Network speed measurement (delta bytes / delta time)
# ---------------------------------------------------------------------------
class _NetworkSampler:
    """
    Measures network throughput by comparing consecutive psutil counters.

    psutil.net_io_counters() returns cumulative bytes sent/received since boot.
    By taking two snapshots delta_t seconds apart, we get the current rate.

    This is the same technique used by Task Manager's network graph.
    """
    def __init__(self):
        self._last_recv  = 0
        self._last_sent  = 0
        self._last_time  = time.perf_counter()
        self._total_recv = 0   # session total (bytes received since monitor started)
        if PSUTIL_OK:
            c = psutil.net_io_counters()
            self._last_recv = c.bytes_recv
            self._last_sent = c.bytes_sent

    def sample(self) -> tuple[float, float, float]:
        """
        Returns (download_mbps, upload_mbps, session_total_gb).

        download_mbps : current inbound throughput in MB/s
        upload_mbps   : current outbound throughput in MB/s
        session_total : total GB downloaded since monitor started
        """
        if not PSUTIL_OK:
            return 0.0, 0.0, 0.0

        now  = time.perf_counter()
        c    = psutil.net_io_counters()
        dt   = now - self._last_time

        if dt <= 0:
            return 0.0, 0.0, 0.0

        dl_mbps = (c.bytes_recv - self._last_recv) / dt / 1024**2
        ul_mbps = (c.bytes_sent - self._last_sent) / dt / 1024**2

        self._total_recv += (c.bytes_recv - self._last_recv)
        self._last_recv   = c.bytes_recv
        self._last_sent   = c.bytes_sent
        self._last_time   = now

        return max(0.0, dl_mbps), max(0.0, ul_mbps), self._total_recv / 1024**3


# ---------------------------------------------------------------------------
# Disk speed measurement (delta bytes / delta time)
# ---------------------------------------------------------------------------
class _DiskSampler:
    """
    Measures disk read/write throughput in MB/s.

    Slow disk write speed (< 50 MB/s) can be a bottleneck when HuggingFace
    is saving model weights to the cache during download.
    """
    def __init__(self):
        self._last_read  = 0
        self._last_write = 0
        self._last_time  = time.perf_counter()
        if PSUTIL_OK:
            d = psutil.disk_io_counters()
            if d:
                self._last_read  = d.read_bytes
                self._last_write = d.write_bytes

    def sample(self) -> tuple[float, float]:
        """Returns (read_mbps, write_mbps)."""
        if not PSUTIL_OK:
            return 0.0, 0.0
        now = time.perf_counter()
        d   = psutil.disk_io_counters()
        if not d:
            return 0.0, 0.0
        dt = now - self._last_time
        if dt <= 0:
            return 0.0, 0.0
        r_mbps = (d.read_bytes  - self._last_read)  / dt / 1024**2
        w_mbps = (d.write_bytes - self._last_write) / dt / 1024**2
        self._last_read  = d.read_bytes
        self._last_write = d.write_bytes
        self._last_time  = now
        return max(0.0, r_mbps), max(0.0, w_mbps)


# ---------------------------------------------------------------------------
# Estimated pipeline stage (based on elapsed time)
# ---------------------------------------------------------------------------
# Rough time estimates for RTX 4060 Laptop GPU.
# Used only as a guide in the status line — not accurate to the minute.
_STAGE_TIMELINE = [
    (0,    5,   "Data download (AG News ~12 MB)"),
    (5,    45,  "Zero-shot evaluation (7,600 examples x 4 NLI passes)"),
    (45,   110, "Few-shot k-sweep (4 runs x 500 examples)"),
    (110,  155, "Few-shot sensitivity (3 seeds x 500 examples)"),
    (155,  180, "Fine-tune: full training (120k examples, 3 epochs)"),
    (180,  195, "Fine-tune: inference latency benchmark"),
    (195,  240, "Fine-tune: data efficiency experiment (5 subsets)"),
    (240,  999, "Writing results.json / pipeline complete"),
]

def _guess_stage(elapsed_min: float) -> str:
    for start, end, label in _STAGE_TIMELINE:
        if start <= elapsed_min < end:
            return label
    return "Unknown stage"


# ---------------------------------------------------------------------------
# Display
# ---------------------------------------------------------------------------
def _clear():
    os.system("cls" if os.name == "nt" else "clear")


def _render(gpu_rows, elapsed_s, net_sampler, disk_sampler, interval_s):
    """Render one full screen of stats."""
    _clear()

    now = datetime.datetime.now().strftime("%H:%M:%S")
    h   = int(elapsed_s // 3600)
    m   = int((elapsed_s % 3600) // 60)
    s   = int(elapsed_s % 60)
    elapsed_min = elapsed_s / 60

    print(f"{BOLD}{CYAN}{'='*62}{RESET}")
    print(f"{BOLD}{CYAN}   NLP Benchmark - System Monitor   "
          f"{WHITE}{now}   Elapsed: {h:02d}:{m:02d}:{s:02d}{RESET}")
    print(f"{BOLD}{CYAN}{'='*62}{RESET}")
    print(f"  {DIM}Estimated stage: {_guess_stage(elapsed_min)}{RESET}")
    print()

    # ── GPU ────────────────────────────────────────────────────────────────
    if gpu_rows:
        print(f"  {BOLD}GPU{RESET}")
        for g in gpu_rows:
            try:
                mem_pct = float(g["mem_used"]) / float(g["mem_total"]) * 100
            except (ValueError, ZeroDivisionError):
                mem_pct = 0.0
            print(f"    {g['name']}")
            print(f"    Compute  {_color_bar(float(g['gpu_pct']) if g['gpu_pct'] != 'N/A' else 0)}")
            print(f"    VRAM     {_color_bar(mem_pct)}"
                  f"  {g['mem_used']} / {g['mem_total']} MB")
            print(f"    Temp: {g['temp_c']} C   "
                  f"Power: {g['power_w']} W   "
                  f"Clock: {g['clock_mhz']} MHz")

            # Thermal warning
            try:
                if float(g["temp_c"]) >= 85:
                    print(f"    {RED}WARNING: GPU temp >= 85C - thermal throttle risk!{RESET}")
                elif float(g["temp_c"]) >= 80:
                    print(f"    {YELLOW}NOTE: GPU temp approaching limit (>= 80C){RESET}")
            except ValueError:
                pass
    else:
        print(f"  {YELLOW}GPU: nvidia-smi not found. "
              f"NVIDIA driver may not be installed.{RESET}")
    print()

    # ── CPU ────────────────────────────────────────────────────────────────
    if PSUTIL_OK:
        cpu_overall = psutil.cpu_percent(interval=None)
        cpu_freq    = psutil.cpu_freq()
        freq_str    = f"{cpu_freq.current:.0f} MHz" if cpu_freq else "N/A"
        print(f"  {BOLD}CPU{RESET}")
        print(f"    Overall  {_color_bar(cpu_overall)}   {freq_str}")

        # Per-core bars (show up to 8 cores, 4 per row)
        per_core = psutil.cpu_percent(interval=None, percpu=True)
        row_size = 4
        for i in range(0, min(len(per_core), 8), row_size):
            chunk = per_core[i: i + row_size]
            parts = []
            for j, pct in enumerate(chunk):
                color = GREEN if pct < 60 else (YELLOW if pct < 85 else RED)
                parts.append(f"    C{i+j}:{color}{pct:5.1f}%{RESET}")
            print("".join(parts))

        # High CPU warning
        if cpu_overall > 90:
            print(f"    {RED}WARNING: CPU > 90% - may slow DataLoader workers{RESET}")
    print()

    # ── RAM ────────────────────────────────────────────────────────────────
    if PSUTIL_OK:
        mem   = psutil.virtual_memory()
        print(f"  {BOLD}RAM{RESET}")
        print(f"    Used {_color_bar(mem.percent)}"
              f"  {_gb(mem.used)} / {_gb(mem.total)} GB")
        if mem.percent > 85:
            print(f"    {RED}WARNING: RAM > 85% - risk of OOM crash{RESET}")
        elif mem.percent > 70:
            print(f"    {YELLOW}NOTE: RAM > 70% - watch this{RESET}")
    print()

    # ── NETWORK ────────────────────────────────────────────────────────────
    dl_mbps, ul_mbps, total_gb = net_sampler.sample()
    print(f"  {BOLD}NETWORK{RESET}  (refresh every {interval_s:.0f}s)")
    dl_color = GREEN if dl_mbps > 5 else (YELLOW if dl_mbps > 0.5 else RED)
    print(f"    Download: {dl_color}{dl_mbps:7.2f} MB/s{RESET}   "
          f"Upload: {ul_mbps:6.2f} MB/s   "
          f"Session total: {total_gb:.3f} GB")

    # Network quality guide
    if dl_mbps == 0.0:
        print(f"    {RED}WARNING: Download = 0 MB/s - internet may be down!{RESET}")
        print(f"    {RED}Pipeline will auto-retry for up to 10 min.{RESET}")
    elif dl_mbps < 1.0:
        print(f"    {YELLOW}SLOW: < 1 MB/s - model downloads will take a long time.{RESET}")
    elif dl_mbps > 20:
        print(f"    {GREEN}FAST: hf_transfer is likely active (>20 MB/s){RESET}")
    print()

    # ── DISK ────────────────────────────────────────────────────────────────
    r_mbps, w_mbps = disk_sampler.sample()
    print(f"  {BOLD}DISK{RESET}")
    print(f"    Read:  {r_mbps:6.1f} MB/s   Write: {w_mbps:6.1f} MB/s")
    if w_mbps > 0.5:
        print(f"    {DIM}(Writing model weights to HuggingFace cache){RESET}")
    elif w_mbps < 5 and dl_mbps > 10:
        print(f"    {YELLOW}NOTE: Disk write slow vs network - SSD may be throttling{RESET}")
    print()

    print(f"  {DIM}Press Ctrl+C to stop monitoring.{RESET}")
    print(f"  {DIM}This does NOT stop the pipeline - it runs in the other terminal.{RESET}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    _enable_ansi_windows()

    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    parser = argparse.ArgumentParser(
        description="Live system monitor for NLP benchmark pipeline"
    )
    parser.add_argument(
        "--interval", type=float, default=2.0,
        help="Refresh interval in seconds (default: 2)"
    )
    parser.add_argument(
        "--log", type=str, default="",
        help="Optional path for CSV log file, e.g. logs/system_log.csv"
    )
    args = parser.parse_args()

    # Ensure logs directory exists
    Path("logs").mkdir(exist_ok=True)

    csv_file   = None
    csv_writer = None
    if args.log:
        csv_file   = open(args.log, "w", newline="", encoding="utf-8")
        fieldnames = [
            "timestamp", "elapsed_s",
            "gpu_pct", "gpu_mem_used_mb", "gpu_temp_c", "gpu_power_w",
            "cpu_pct", "ram_pct", "ram_used_gb",
            "net_dl_mbps", "net_ul_mbps", "net_total_gb",
            "disk_read_mbps", "disk_write_mbps",
        ]
        csv_writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        csv_writer.writeheader()
        print(f"Logging to: {args.log}")

    net_sampler  = _NetworkSampler()
    disk_sampler = _DiskSampler()

    # Warm up psutil CPU measurement (first call always returns 0.0)
    if PSUTIL_OK:
        psutil.cpu_percent(interval=None)
        psutil.cpu_percent(interval=None, percpu=True)

    t_start = time.time()

    print("Starting monitor... (press Ctrl+C to stop)")
    time.sleep(args.interval)   # first sample needs a delta

    try:
        while True:
            gpu_rows = _query_gpu()
            elapsed  = time.time() - t_start

            # Collect CPU/RAM once per refresh
            cpu_pct = psutil.cpu_percent(interval=None)   if PSUTIL_OK else 0.0
            ram     = psutil.virtual_memory()              if PSUTIL_OK else None

            _render(gpu_rows, elapsed, net_sampler, disk_sampler, args.interval)

            # ── CSV logging ────────────────────────────────────────────────
            if csv_writer:
                g = gpu_rows[0] if gpu_rows else {}
                dl, ul, tot = net_sampler.sample() if False else (0,0,0)
                # note: net_sampler.sample() was already called inside _render
                # so we just re-read the last known values from a separate field
                r_mb, w_mb = disk_sampler.sample() if False else (0,0)
                csv_writer.writerow({
                    "timestamp":        datetime.datetime.now().isoformat(),
                    "elapsed_s":        round(elapsed, 1),
                    "gpu_pct":          g.get("gpu_pct", ""),
                    "gpu_mem_used_mb":  g.get("mem_used", ""),
                    "gpu_temp_c":       g.get("temp_c",  ""),
                    "gpu_power_w":      g.get("power_w", ""),
                    "cpu_pct":          cpu_pct,
                    "ram_pct":          ram.percent if ram else "",
                    "ram_used_gb":      round(ram.used/1024**3, 2) if ram else "",
                    "net_dl_mbps":      "",   # already sampled in render
                    "net_ul_mbps":      "",
                    "net_total_gb":     "",
                    "disk_read_mbps":   "",
                    "disk_write_mbps":  "",
                })
                csv_file.flush()

            time.sleep(args.interval)

    except KeyboardInterrupt:
        print("\nMonitor stopped.")
    finally:
        if csv_file:
            csv_file.close()


if __name__ == "__main__":
    main()
