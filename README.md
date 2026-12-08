# edge-ai-profiler

A CPU-based Python CLI tool comparing **FP32 and INT8** ONNX models across file size, execution speed, memory usage, CPU utilization, and classification accuracy—generating terminal tables along with structured JSON and Markdown reports.

Built with Python 3.10+ and ONNX Runtime without requiring a GPU, PyTorch, or C++ build tools.

## Overview

Converting 32-bit floating-point models (FP32) to 8-bit integers (INT8) through quantization significantly reduces model file size. However, on standard laptop CPUs, smaller file size does not automatically guarantee faster execution.

`edge-ai-profiler` evaluates an FP32 baseline and its INT8 counterpart on the same test set under consistent settings so you can inspect the actual trade-offs locally and save reproducible comparison reports.

## Key Features

- **Reproducible Local Pipeline:** Trains a local 3-layer MLP (`scikit-learn`), exports it to an FP32 ONNX model, creates a dynamically quantized INT8 (`QUInt8`) version via ONNX Runtime, and saves a fixed test split using a configurable random seed.
- **External ONNX Model Support:** Evaluates any user-provided FP32/INT8 `.onnx` model pair along with `.npy` test features and labels.
- **Consistent Timing Setup:** Runs untimed warm-up iterations before timed measurements (`time.perf_counter()`) over equal-sized batches, reporting summary timing statistics (mean, median, min, max, and p95).
- **Resource Monitoring:** Tracks process memory (RSS) and CPU usage with `psutil` outside the timed inference loop so monitoring overhead does not affect timing results.
- **Automated Reporting:** Prints a formatted summary table in the terminal and exports structured `.json` and `.md` reports including basic system and runtime metadata.

## Project Structure

```text
edge-ai-profiler/
├── profiler/
│   ├── __init__.py
│   ├── schemas.py            # Data classes and configuration validation
│   ├── metrics.py            # Model size, timing stats, accuracy, and RAM/CPU tracking
│   └── benchmark.py          # Warm-up/timed run orchestration and comparison summary
├── runners/
│   ├── __init__.py
│   ├── model_builder.py      # Local FP32 ONNX export and dynamic INT8 quantization
│   └── onnx_runner.py        # CPU-only ONNX Runtime session wrapper
├── reporting/
│   ├── __init__.py
│   ├── cli_view.py           # Terminal table formatter
│   └── exporters.py          # JSON and Markdown report exporters
├── tests/
│   ├── __init__.py
│   ├── test_metrics.py       # Metric calculations and resource monitor unit tests
│   ├── test_model_builder.py # Model generation, caching, and reproducibility tests
│   └── test_benchmark.py     # End-to-end execution, export, and CLI tests
├── .gitignore
├── main.py                   # CLI entry point (argparse)
├── pyproject.toml            # pytest configuration
├── README.md
└── requirements.txt
```

## Quick Start

### 1. Clone and Set Up a Virtual Environment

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

### 2. Run the Default Comparison

```powershell
python main.py --warmup-runs 10 --runs 50 --batch-size 64
```

This generates cached FP32 and INT8 ONNX models under `models/`, runs the CPU evaluation, prints the summary table, and writes:
- `reports/benchmark_report.json`
- `reports/benchmark_report.md`

### 3. Evaluate External ONNX Models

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
| `--report-name` | `benchmark_report` | Base filename for exported reports |
| `--warmup-runs` | `10` | Untimed warm-up iterations run before timing starts |
| `--runs` | `50` | Timed inference iterations per model |
| `--batch-size` | `64` | Number of samples processed per inference call |
| `--threads` | `auto` | Optional ONNX Runtime CPU thread limit (`intra_op_num_threads`) |
| `--seed` | `42` | Random seed for reproducible local dataset and model creation |
| `--force-rebuild` | `False` | Retrain and overwrite cached local models and test arrays |
| `--no-export` | `False` | Display terminal output without writing JSON/Markdown files |
| `--fp32-model`, `--int8-model`, `--test-features`, `--test-labels` | `None` | Provide all four paths together to evaluate external ONNX models |

## Sample Results

Execution times vary depending on CPU hardware, power mode, and thread count. On a standard x64 laptop CPU (`batch_size=64`, `warmup_runs=10`, `runs=50`), a sample run on the built-in 3-layer MLP (`1024 -> 512 -> 256`) produced:

| Metric | FP32 (Baseline) | INT8 (Dynamic `QUInt8`) | Comparison |
| :--- | ---: | ---: | :--- |
| Model File Size | 2.77 MB | 0.70 MB | **-74.7% smaller** |
| Test Accuracy | 79.40% | 79.40% | **No accuracy drop** |
| Avg. Execution Time | 0.63 ms | 2.47 ms | Slower on CPU due to dynamic quantization overhead on a small model |

This illustrates a practical trade-off: dynamic INT8 quantization reduces storage size significantly without hurting accuracy here, while CPU speedups generally depend on larger models or hardware with stronger INT8 support.

## Evaluation Notes

1. **No Data Leakage:** `StandardScaler` is fit only on the training split, and the held-out test set is saved to disk so both models are evaluated on identical inputs.
2. **Warm-Up Separation:** Untimed warm-up runs execute first so initial startup overhead does not skew timed runs.
3. **Uniform Batches:** Timed loops run only over equal-sized batches to keep comparisons consistent, while accuracy is computed across the full test set.
4. **Separate Resource Checks:** Memory and CPU readings via `psutil` are collected outside the timing block.

## Running Tests

```powershell
pytest -v
```

The test suite includes 17 unit and integration tests covering metric calculations, resource tracking, deterministic model caching, JSON/Markdown export, and CLI validation.