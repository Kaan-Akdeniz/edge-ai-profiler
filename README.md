# Edge AI Quantization & Benchmarking Profiler

A deterministic, CPU-only Python CLI laboratory for profiling **FP32 vs. INT8** ONNX model trade-offs—measuring disk footprint, inference latency distribution (`mean`, `p50`, `p95`, `min`, `max`), throughput, process-level RAM/CPU usage, and classification accuracy under controlled conditions.

Built with pure Python 3.10+ and ONNX Runtime without requiring a GPU, PyTorch, or C++ compilation toolchains.

## Why This Tool Exists

Deploying neural networks to edge and CPU-constrained environments requires quantization (typically compressing 32-bit floating-point weights to 8-bit integers). While quantization reliably shrinks model storage, real-world CPU latency gains depend heavily on model size, batch size, and CPU instruction set support (such as AVX2 vs. AVX-512 VNNI).

Rather than assuming INT8 is uniformly faster, `edge-ai-profiler` evaluates an FP32 baseline and its INT8 counterpart on the exact same held-out test set and exports reproducible terminal, JSON, and Markdown comparison reports.

## Key Capabilities

- **Self-Contained & Reproducible Pipeline:** Trains a deterministic local FP32 MLP (`scikit-learn`), exports a clean `MatMul -> Add -> Relu` ONNX graph, applies dynamic `QUInt8` quantization via ONNX Runtime, and persists a fixed test split using a configurable random seed.
- **External ONNX Model Support:** Benchmarks any user-supplied FP32/INT8 `.onnx` model pair along with `.npy` test features and labels.
- **Noise-Aware Latency Profiling:** Separates untimed warm-up iterations from timed runs, uses `time.perf_counter()` over uniform batch sizes, and reports tail latency (`p95`) alongside median (`p50`) and mean values.
- **Process Resource Tracking:** Captures peak resident memory (`RSS`), memory delta, and core-normalized CPU utilization (`0–100%`) outside the timed inference window so profiler overhead does not skew latency.
- **Automated Reporting:** Prints an aligned ASCII summary table to the terminal and writes structured `.json` and GitHub-flavored `.md` reports containing host hardware and runtime metadata.

## Architecture

```text
edge-ai-profiler/
├── profiler/
│   ├── __init__.py
│   ├── schemas.py          # Immutable dataclasses and config validation
│   ├── metrics.py          # Size, latency percentiles, accuracy, throughput, RSS/CPU monitor
│   └── benchmark.py        # Warm-up/timed run orchestration and trade-off summary
├── runners/
│   ├── __init__.py
│   ├── model_builder.py    # Deterministic FP32 ONNX export and dynamic INT8 quantization
│   └── onnx_runner.py      # CPU-only ONNX Runtime InferenceSession wrapper
├── reporting/
│   ├── __init__.py
│   ├── cli_view.py         # Aligned terminal table formatter
│   └── exporters.py        # Automated JSON and Markdown report generators
├── tests/
│   ├── __init__.py
│   ├── test_metrics.py     # Metric math and resource monitor unit tests
│   ├── test_model_builder.py # Model generation, caching, and determinism tests
│   └── test_benchmark.py   # End-to-end benchmark, export, and CLI tests
├── .gitignore
├── main.py                 # argparse CLI entry point
├── pyproject.toml          # pytest configuration
├── README.md
└── requirements.txt
```

## Quick Start

### 1. Clone and Create a Virtual Environment

**Windows (PowerShell):**
```powershell
git clone https://github.com/Kaan-Akdeniz/edge-ai-profiler.git
cd edge-ai-profiler
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**Linux / macOS:**
```bash
git clone https://github.com/Kaan-Akdeniz/edge-ai-profiler.git
cd edge-ai-profiler
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run the Default Benchmark

```powershell
python main.py --warmup-runs 10 --runs 50 --batch-size 64
```

This generates cached FP32 and INT8 ONNX models under `models/`, runs the CPU benchmark, prints the comparison table, and writes:
- `reports/benchmark_report.json`
- `reports/benchmark_report.md`

### 3. Benchmark External ONNX Models

```powershell
python main.py `
  --fp32-model path/to/model_fp32.onnx `
  --int8-model path/to/model_int8.onnx `
  --test-features path/to/x_test.npy `
  --test-labels path/to/y_test.npy `
  --threads 1 `
  --report-name custom_experiment
```

## CLI Options

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--models-dir` | `models` | Directory for auto-generated ONNX models and test arrays |
| `--output-dir` | `reports` | Directory for exported JSON and Markdown reports |
| `--report-name` | `benchmark_report` | Base filename stem for exported reports |
| `--warmup-runs` | `10` | Untimed warm-up iterations executed before measurement |
| `--runs` | `50` | Timed inference iterations per model |
| `--batch-size` | `64` | Samples processed per inference call |
| `--threads` | `auto` | Optional ONNX Runtime `intra_op_num_threads` CPU limit |
| `--seed` | `42` | Random seed for deterministic local dataset and model creation |
| `--force-rebuild` | `False` | Retrain and overwrite cached local models and test arrays |
| `--no-export` | `False` | Display terminal output without writing JSON/Markdown files |
| `--fp32-model`, `--int8-model`, `--test-features`, `--test-labels` | `None` | Provide all four paths together to benchmark external ONNX models |

## Sample Trade-off Findings

Actual latency and throughput numbers vary across CPUs, power profiles, and thread counts. On a consumer x64 laptop CPU (`batch_size=64`, `warmup_runs=10`, `runs=50`), a typical run on the built-in 3-layer MLP (`1024 -> 512 -> 256`) produces:

| Metric | FP32 (Baseline) | INT8 (Dynamic `QUInt8`) | Trade-off |
| :--- | ---: | ---: | ---: |
| Model File Size | 2.77 MB | 0.70 MB | **-74.7% disk footprint** |
| Test Accuracy | 79.40% | 79.40% | **0.00 pp delta** |
| Latency Mean / p95 | 0.63 ms / 0.71 ms | 2.47 ms / 2.04 ms | Dynamic activation quantization overhead exceeds matmul savings on small models without VNNI |

This highlights why empirical hardware-specific profiling matters: dynamic INT8 quantization achieves strong storage compression with negligible accuracy loss here, whereas latency speedup typically appears on larger models, static quantization pipelines, or CPUs with dedicated INT8 vector instructions.

## Measurement Methodology

1. **Deterministic Data Split:** Feature scaling (`StandardScaler`) is fit exclusively on the training partition to prevent data leakage, and the test split is saved to disk so both models see identical inputs.
2. **Warm-up Isolation:** ONNX Runtime arena allocations and CPU caches are primed during untimed warm-up iterations before any latency sample is recorded.
3. **Uniform Batching:** Timed loops iterate only over equal-sized contiguous `float32` batches so smaller trailing batches cannot artificially lower latency metrics; full-dataset accuracy is evaluated separately across all test samples.
4. **Out-of-Band Resource Sampling:** `psutil` RSS snapshots are taken outside the `perf_counter()` block, and process CPU percentage is divided by logical core count to express utilization on a `0–100%` machine scale.

## Running Tests

```powershell
pytest -v
```

The test suite verifies metric math, resource monitor lifecycle guards, deterministic model creation/caching, JSON/Markdown serialization, and CLI error handling (17 tests).