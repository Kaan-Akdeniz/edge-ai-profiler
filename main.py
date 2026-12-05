"""CLI entry point for the Edge AI Quantization & Benchmarking Profiler."""

import argparse
from collections.abc import Sequence
from pathlib import Path
import sys

import numpy as np

from profiler.benchmark import run_artifacts_benchmark, run_comparison_benchmark
from profiler.schemas import BenchmarkConfig, ComparisonReport, ModelConfig
from reporting.cli_view import print_comparison_report
from reporting.exporters import DEFAULT_REPORT_BASENAME, export_reports
from runners.model_builder import build_models_and_dataset

DEFAULT_MODELS_DIR = Path("models")
DEFAULT_REPORTS_DIR = Path("reports")
DEFAULT_WARMUP_RUNS = 10
DEFAULT_BENCHMARK_RUNS = 50
DEFAULT_BATCH_SIZE = 64
DEFAULT_RANDOM_SEED = 42


def build_argument_parser() -> argparse.ArgumentParser:
    """Creates and configures the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="edge-ai-profiler",
        description=(
            "Benchmark FP32 vs INT8 ONNX models on CPU and export "
            "structured JSON/Markdown comparison reports."
        ),
    )

    parser.add_argument(
        "--models-dir",
        type=Path,
        default=DEFAULT_MODELS_DIR,
        help="Directory for auto-generated ONNX models and test data (default: models).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_REPORTS_DIR,
        help="Directory for exported JSON and Markdown reports (default: reports).",
    )
    parser.add_argument(
        "--report-name",
        type=str,
        default=DEFAULT_REPORT_BASENAME,
        help="Base filename stem for exported reports (default: benchmark_report).",
    )
    parser.add_argument(
        "--warmup-runs",
        type=int,
        default=DEFAULT_WARMUP_RUNS,
        help="Number of untimed warm-up iterations per model (default: 10).",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=DEFAULT_BENCHMARK_RUNS,
        help="Number of timed inference iterations per model (default: 50).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="Number of samples per inference batch (default: 64).",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="Optional ONNX Runtime intra-op CPU thread limit (default: auto).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_RANDOM_SEED,
        help="Random seed for deterministic local dataset and model generation (default: 42).",
    )
    parser.add_argument(
        "--force-rebuild",
        action="store_true",
        help="Retrain the local FP32 model and regenerate INT8/test files even if cached.",
    )
    parser.add_argument(
        "--no-export",
        action="store_true",
        help="Print results to the terminal without writing JSON or Markdown files.",
    )

    custom_group = parser.add_argument_group(
        "Custom ONNX models (optional)",
        "Provide all four paths together to benchmark external FP32/INT8 ONNX models.",
    )
    custom_group.add_argument(
        "--fp32-model",
        type=Path,
        default=None,
        help="Path to an external FP32 ONNX model.",
    )
    custom_group.add_argument(
        "--int8-model",
        type=Path,
        default=None,
        help="Path to an external INT8 ONNX model.",
    )
    custom_group.add_argument(
        "--test-features",
        type=Path,
        default=None,
        help="Path to a NumPy (.npy) array of test features.",
    )
    custom_group.add_argument(
        "--test-labels",
        type=Path,
        default=None,
        help="Path to a NumPy (.npy) array of ground-truth test labels.",
    )
    return parser


def _execute_benchmark(
    args: argparse.Namespace,
    benchmark_config: BenchmarkConfig,
) -> ComparisonReport:
    custom_paths = (
        args.fp32_model,
        args.int8_model,
        args.test_features,
        args.test_labels,
    )
    provided_count = sum(path is not None for path in custom_paths)

    if 0 < provided_count < len(custom_paths):
        raise ValueError(
            "Custom model mode requires all four options: "
            "--fp32-model, --int8-model, --test-features, and --test-labels."
        )

    if provided_count == len(custom_paths):
        for file_path in custom_paths:
            if not file_path.exists():
                raise FileNotFoundError(f"Input file not found: {file_path}")

        test_features = np.load(args.test_features)
        test_labels = np.load(args.test_labels)
        return run_comparison_benchmark(
            fp32_path=args.fp32_model,
            int8_path=args.int8_model,
            test_features=test_features,
            test_labels=test_labels,
            config=benchmark_config,
            fp32_model_name=args.fp32_model.stem,
            int8_model_name=args.int8_model.stem,
        )

    model_config = ModelConfig(random_seed=args.seed)
    artifacts = build_models_and_dataset(
        models_dir=args.models_dir,
        config=model_config,
        force_rebuild=args.force_rebuild,
    )
    return run_artifacts_benchmark(artifacts=artifacts, config=benchmark_config)


def run_cli(argv: Sequence[str] | None = None) -> int:
    """Parses CLI arguments, runs the benchmark, and displays/exports results.

    Args:
        argv: Optional command-line argument list. Uses `sys.argv[1:]` if None.

    Returns:
        Process exit code (`0` on success, non-zero on failure).
    """
    parser = build_argument_parser()
    args = parser.parse_args(argv)

    try:
        benchmark_config = BenchmarkConfig(
            warmup_runs=args.warmup_runs,
            benchmark_runs=args.runs,
            batch_size=args.batch_size,
            intra_op_num_threads=args.threads,
        )
        report = _execute_benchmark(args=args, benchmark_config=benchmark_config)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print_comparison_report(report)

    if not args.no_export:
        json_path, markdown_path = export_reports(
            report=report,
            output_dir=args.output_dir,
            base_filename=args.report_name,
        )
        print(f"Exported JSON report     : {json_path}")
        print(f"Exported Markdown report : {markdown_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(run_cli())