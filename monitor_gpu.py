"""
monitor_gpu.py — Live GPU monitoring companion script.
Run this in a SEPARATE terminal while the pipeline or notebook executes.

Usage:
    python monitor_gpu.py                       # refresh every 2 s
    python monitor_gpu.py --interval 5          # refresh every 5 s
    python monitor_gpu.py --log logs/gpu.csv    # also write CSV log

Output: colour-coded bars for GPU utilisation, VRAM, temperature, power.
Works on Windows, Linux, and macOS (requires nvidia-smi in PATH).
"""
import argparse
import csv
import datetime
import os
import subprocess
import sys
import time


def _query_nvidia_smi():
    """
    Call nvidia-smi and return a list of per-GPU stat dicts.
    Returns an empty list if nvidia-smi is not found or fails.
    """
    try:
        cmd = [
            "nvidia-smi",
            "--query-gpu=index,name,utilization.gpu,utilization.memory,"
                         "memory.used,memory.free,memory.total,"
                         "temperature.gpu,power.draw",
            "--format=csv,noheader,nounits",
        ]
        out  = subprocess.check_output(cmd, text=True, errors="replace").strip()
        rows = []
        for line in out.splitlines():
            p = [x.strip() for x in line.split(",")]
            rows.append({
                "index":      p[0],
                "name":       p[1],
                "gpu_pct":    p[2],
                "mem_pct":    p[3],
                "mem_used":   p[4],
                "mem_free":   p[5],
                "mem_total":  p[6],
                "temp_c":     p[7],
                "power_w":    p[8],
            })
        return rows
    except (subprocess.CalledProcessError, FileNotFoundError):
        return []


def _bar(pct_str: str, width: int = 28) -> str:
    """Render a compact ASCII progress bar with ANSI colour."""
    try:
        pct = float(pct_str)
    except ValueError:
        pct = 0.0
    filled = int(width * pct / 100)
    bar    = "#" * filled + "-" * (width - filled)
    # Green < 60 %, Yellow < 85 %, Red >= 85 %
    if pct < 60:
        color = "\033[92m"
    elif pct < 85:
        color = "\033[93m"
    else:
        color = "\033[91m"
    return f"{color}[{bar}]\033[0m {pct:5.1f}%"


def _clear():
    os.system("cls" if os.name == "nt" else "clear")


def _display(rows, elapsed_s: float):
    _clear()
    # Use only ASCII in the header so cp1252 consoles don't crash
    print("=" * 58)
    print("     NLP Benchmark - Live GPU Monitor")
    print("=" * 58)
    now = datetime.datetime.now().strftime("%H:%M:%S")
    h, m, s = int(elapsed_s // 3600), int((elapsed_s % 3600) // 60), int(elapsed_s % 60)
    print(f"  Clock: {now}   Elapsed: {h:02d}:{h:02d}:{s:02d}")
    # Corrected — was showing h twice
    h2 = int(elapsed_s // 3600)
    m2 = int((elapsed_s % 3600) // 60)
    s2 = int(elapsed_s % 60)
    # overwrite the line above
    print(f"\033[1A\033[2K  Clock: {now}   Elapsed: {h2:02d}:{m2:02d}:{s2:02d}")
    print()

    if not rows:
        print("  nvidia-smi not found.")
        print("  Is the NVIDIA driver installed?")
        print("  Alternatively, watch task manager GPU tab.")
        return

    for g in rows:
        try:
            mem_pct = float(g["mem_used"]) / float(g["mem_total"]) * 100
        except (ValueError, ZeroDivisionError):
            mem_pct = 0.0
        print(f"  GPU {g['index']}: {g['name']}")
        print(f"  Compute  {_bar(g['gpu_pct'])}")
        print(f"  VRAM     {_bar(str(mem_pct))}  {g['mem_used']} / {g['mem_total']} MB")
        print(f"  Temp: {g['temp_c']} C   Power: {g['power_w']} W")
        print()

    print("  Press Ctrl+C to stop.")


def main():
    # Ensure output is UTF-8 even on Windows cp1252 terminals
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    parser = argparse.ArgumentParser(description="Live GPU monitor for NLP benchmark")
    parser.add_argument("--interval", type=float, default=2.0,
                        help="Refresh interval in seconds (default: 2)")
    parser.add_argument("--log", type=str, default="",
                        help="Optional CSV log file path")
    args = parser.parse_args()

    csv_file   = None
    csv_writer = None
    if args.log:
        csv_file   = open(args.log, "w", newline="", encoding="utf-8")
        fieldnames = ["timestamp", "elapsed_s", "gpu_pct",
                      "mem_used_mb", "mem_total_mb", "temp_c", "power_w"]
        csv_writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        csv_writer.writeheader()
        print(f"Logging GPU stats to: {args.log}")

    t_start = time.time()
    try:
        while True:
            rows    = _query_nvidia_smi()
            elapsed = time.time() - t_start
            _display(rows, elapsed)

            if csv_writer and rows:
                g = rows[0]
                csv_writer.writerow({
                    "timestamp":   datetime.datetime.now().isoformat(),
                    "elapsed_s":   round(elapsed, 1),
                    "gpu_pct":     g["gpu_pct"],
                    "mem_used_mb": g["mem_used"],
                    "mem_total_mb":g["mem_total"],
                    "temp_c":      g["temp_c"],
                    "power_w":     g["power_w"],
                })
                csv_file.flush()

            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\nMonitoring stopped.")
    finally:
        if csv_file:
            csv_file.close()


if __name__ == "__main__":
    main()
