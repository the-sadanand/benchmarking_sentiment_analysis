# Benchmark: Zero-Shot vs Few-Shot vs Fine-Tuning (AG News)

A fully containerised, end-to-end benchmark comparing three text-classification paradigms on the AG News dataset using the Hugging Face ecosystem.

---

## Directory Structure

```
benchmark_nlp/
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── run_pipeline.py          ← master orchestrator
├── monitor_gpu.py           ← live GPU dashboard (separate terminal)
├── src/
│   ├── __init__.py
│   ├── data_utils.py        ← AG News loading helpers
│   ├── evaluation.py        ← shared evaluation loop
│   ├── gpu_utils.py         ← VRAM tracking & cleanup
│   ├── zero_shot.py         ← Method 1: BART-large-MNLI
│   ├── few_shot.py          ← Method 2: flan-t5-base
│   └── fine_tuning.py       ← Method 3: distilbert-base-uncased
├── results/
│   └── results.json         ← generated after pipeline completes
└── logs/
    └── pipeline.log
```

---

## Models Used

| Method | Model | VRAM (fp16) | Why |
|---|---|---|---|
| Zero-Shot | `facebook/bart-large-mnli` | ~2.5 GB | Standard NLI-based classifier, no training needed |
| Few-Shot | `google/flan-t5-base` | ~0.6 GB | Instruction-tuned, 250 M params, reliable label output |
| Fine-Tuning | `distilbert-base-uncased` | ~1.5 GB train | Fast, 66 M params, strong accuracy on AG News |

All models run in **fp16** (half-precision) on your RTX 4060 — this roughly halves VRAM usage vs fp32.

---

## How to Run

### Option A — Docker (recommended, single command)

```bash
# Prerequisites: Docker + NVIDIA Container Toolkit installed
# https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html

cd benchmark_nlp
docker-compose up --build
```

Results appear in `./results/results.json` when complete.  
Logs stream to stdout and `./logs/pipeline.log`.

### Option B — Local Python (faster iteration, no Docker overhead)

```bash
# 1. Create a virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the pipeline
python run_pipeline.py
```

---

## Monitoring GPU Usage

### Terminal 1 — run the pipeline

```bash
python run_pipeline.py
# or: docker-compose up --build
```

### Terminal 2 — live GPU dashboard

```bash
# Install extras if not present
pip install psutil

# Launch monitor (refreshes every 2 s)
python monitor_gpu.py

# Or log to CSV as well
python monitor_gpu.py --interval 2 --log logs/gpu_log.csv
```

The monitor shows:
- **Compute utilisation %** — colour-coded bar (green < 60 %, amber < 85 %, red ≥ 85 %)
- **VRAM used / total (MB)** — same colour coding
- **Temperature (°C)** and **Power draw (W)**

### Quick one-liner alternatives

```bash
# nvidia-smi continuous watch (1 s refresh)
watch -n 1 nvidia-smi

# Compact columns only
nvidia-smi dmon -s u           # utilisation stream
nvidia-smi dmon -s m           # memory stream
```

### Regulate / Limit GPU Power (optional, for thermals)

```bash
# Cap power to 100 W (default TDP for RTX 4060 is ~115 W)
sudo nvidia-smi -pl 100

# Restore default
sudo nvidia-smi -pl 115
```

---

## Expected Runtime (RTX 4060, fp16)

| Stage | Approximate Time |
|---|---|
| Zero-shot (7 600 examples) | 25 – 40 min |
| Few-shot k={2,4,8,16} × 500 examples | 60 – 90 min |
| Few-shot sensitivity (3 seeds × 500) | 45 – 60 min |
| Fine-tune full (120 k, 3 epochs) | 15 – 25 min |
| Data efficiency (5 subset sizes) | 20 – 40 min |
| **Total** | **~3 – 4 hours** |

> Zero-shot is slow because it runs a forward pass per label per example (4 NLI inferences each). Few-shot is slow because of auto-regressive generation.

---

## Output Schema (`results/results.json`)

```json
{
  "zero_shot": {
    "accuracy": 0.82,
    "macro_f1": 0.81,
    "median_latency_ms": 150.0,
    "p99_latency_ms": 320.0,
    "peak_gpu_memory_mb": 2600.0
  },
  "few_shot": {
    "k_2":  { "accuracy": 0.70, "macro_f1": 0.69, "median_latency_ms": 210.0, "p99_latency_ms": 450.0 },
    "k_4":  { "accuracy": 0.74, "macro_f1": 0.73, "median_latency_ms": 230.0, "p99_latency_ms": 460.0 },
    "k_8":  { "accuracy": 0.76, "macro_f1": 0.75, "median_latency_ms": 260.0, "p99_latency_ms": 490.0 },
    "k_16": { "accuracy": 0.77, "macro_f1": 0.76, "median_latency_ms": 310.0, "p99_latency_ms": 520.0 },
    "peak_gpu_memory_mb": 700.0,
    "sensitivity_k_8": { "accuracy_mean": 0.76, "accuracy_std": 0.015 }
  },
  "fine_tuned": {
    "training_time_minutes": 20.0,
    "peak_training_gpu_memory_mb": 1500.0,
    "evaluation": { "accuracy": 0.94, "macro_f1": 0.94 },
    "inference_bs_1":   { "median_latency_ms": 8.0,  "p99_latency_ms": 15.0 },
    "inference_bs_128": { "median_latency_ms": 0.6,  "p99_latency_ms": 1.2  },
    "peak_inference_gpu_memory_mb": 600.0,
    "data_efficiency": {
      "n_100":    { "accuracy": 0.72 },
      "n_500":    { "accuracy": 0.82 },
      "n_2000":   { "accuracy": 0.89 },
      "n_10000":  { "accuracy": 0.93 },
      "n_120000": { "accuracy": 0.94 }
    }
  }
}
```

---

## Decision Guide — Which Approach Should You Use?

```
New text classification problem
           │
           ▼
  Do you have labeled training data?
  ┌─────────────────────────────────┐
  │ NO (or < 50 examples)           │ YES
  │                                 │
  ▼                                 ▼
Zero-Shot         How much labeled data?
(bart-large-mnli) ┌────────────────────────────────────────┐
  • No GPU needed │ 50 – 2 000 examples                    │ > 2 000 examples
  for setup       │                                        │
  • Labels can    ▼                                        ▼
    change freely Few-Shot (k=8–16)               Fine-Tuning
  • Expect ~80%   • No training needed             (distilbert / roberta)
    accuracy      • Good for prototyping           • Best accuracy (>93%)
                  • Sensitive to prompt            • Fastest inference
                  • Expect ~75–80% accuracy        • Labels are fixed
                  • Slow inference                 • Needs GPU for training
                  │                                │
                  ▼                                ▼
          Do you need < 50 ms      Do you need throughput?
          single-request latency?  Use batching (bs=128)
          → Fine-tune anyway       → per-example latency ×10 lower
```

### Quick Rules of Thumb

| Situation | Recommendation |
|---|---|
| Prototype / no data | Zero-shot |
| Dynamic labels (change often) | Zero-shot |
| Have 50–2000 examples, can't train | Few-shot |
| Prompt quality is controllable | Few-shot |
| Need >90% accuracy | Fine-tune |
| Latency-sensitive production | Fine-tune (+ batch inference) |
| Domain-specific jargon | Fine-tune |
| Data < 100 examples, need >85% | Hard problem; try zero-shot + data labelling |

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `CUDA out of memory` | Reduce `per_device_train_batch_size` in `fine_tuning.py` (try 16) |
| Docker can't see GPU | Install [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html) |
| Few-shot all `-1` predictions | Model not parsing output; flan-t5-base is default, should work |
| Very slow zero-shot | Normal — BART runs 4 NLI passes per example |
| `results.json` missing keys | Check `logs/pipeline.log` for errors |
