"""JSON and Markdown report exporters for benchmark comparison results."""

from dataclasses import asdict
import json
from pathlib import Path
from typing import Any

from profiler.schemas import ComparisonReport

DEFAULT_REPORT_BASENAME = "benchmark_report"
PERCENT_SCALE = 100.0


def _normalize_for_json(value: Any) -> Any:
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, dict):
        return {key: _normalize_for_json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_normalize_for_json(item) for item in value]
    return value


def report_to_dict(report: ComparisonReport) -> dict[str, Any]:
    """Converts a `ComparisonReport` into a JSON-serializable dictionary."""
    return _normalize_for_json(asdict(report))


def export_json_report(report: ComparisonReport, output_path: Path) -> Path:
    """Writes the benchmark comparison report to a formatted JSON file.

    Args:
        report: Completed comparison report.
        output_path: Destination `.json` file path.

    Returns:
        Path to the written JSON file.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = report_to_dict(report)
    output_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return output_path


def format_markdown_report(report: ComparisonReport) -> str:
    """Renders a `ComparisonReport` as a GitHub-flavored Markdown document."""
    fp32 = report.fp32_result
    int8 = report.int8_result
    tradeoff = report.tradeoff
    cfg = report.benchmark_config
    env = report.environment

    threads_label = (
        str(cfg.intra_op_num_threads)
        if cfg.intra_op_num_threads is not None
        else "auto"
    )
    accuracy_delta_pp = tradeoff.accuracy_delta * PERCENT_SCALE

    lines = [
        "# Edge AI Quantization Benchmark Report",
        "",
        f"- **Generated (UTC):** `{report.timestamp_utc}`",
        f"- **Test Samples:** `{report.test_sample_count}`",
        (
            f"- **Configuration:** `warmup_runs={cfg.warmup_runs}`, "
            f"`benchmark_runs={cfg.benchmark_runs}`, `batch_size={cfg.batch_size}`, "
            f"`intra_op_num_threads={threads_label}`"
        ),
        "",
        "## Model Performance Comparison",
        "",
        f"| Metric | {fp32.precision} (`{fp32.model_name}`) | {int8.precision} (`{int8.model_name}`) |",
        "| :--- | ---: | ---: |",
        f"| File Size (MB) | {fp32.file_size_mb:.2f} | {int8.file_size_mb:.2f} |",
        f"| Accuracy (%) | {fp32.accuracy * PERCENT_SCALE:.2f}% | {int8.accuracy * PERCENT_SCALE:.2f}% |",
        f"| Latency Mean (ms) | {fp32.latency.mean_ms:.3f} | {int8.latency.mean_ms:.3f} |",
        f"| Latency p50 / Median (ms) | {fp32.latency.p50_ms:.3f} | {int8.latency.p50_ms:.3f} |",
        f"| Latency p95 (ms) | {fp32.latency.p95_ms:.3f} | {int8.latency.p95_ms:.3f} |",
        f"| Latency Min (ms) | {fp32.latency.min_ms:.3f} | {int8.latency.min_ms:.3f} |",
        f"| Latency Max (ms) | {fp32.latency.max_ms:.3f} | {int8.latency.max_ms:.3f} |",
        (
            f"| Throughput (samples/s) | {fp32.throughput_samples_per_sec:,.1f} | "
            f"{int8.throughput_samples_per_sec:,.1f} |"
        ),
        f"| Peak RSS (MB) | {fp32.resources.peak_rss_mb:.2f} | {int8.resources.peak_rss_mb:.2f} |",
        f"| RSS Delta (MB) | {fp32.resources.rss_delta_mb:.2f} | {int8.resources.rss_delta_mb:.2f} |",
        (
            f"| Avg CPU Usage (%) | {fp32.resources.avg_cpu_percent:.1f}% | "
            f"{int8.resources.avg_cpu_percent:.1f}% |"
        ),
        "",
        "## Quantization Trade-off Summary (INT8 vs FP32)",
        "",
        "| Trade-off Indicator | Value |",
        "| :--- | ---: |",
        f"| Model Size Reduction | {tradeoff.size_reduction_percent:+.2f}% |",
        f"| Mean Latency Speedup | {tradeoff.speedup_mean_ratio:.2f}x |",
        f"| p95 Latency Speedup | {tradeoff.speedup_p95_ratio:.2f}x |",
        f"| Accuracy Delta (ΔAccuracy) | {tradeoff.accuracy_delta:+.4f} ({accuracy_delta_pp:+.2f} pp) |",
        f"| Peak RSS Delta | {tradeoff.peak_rss_delta_mb:+.2f} MB |",
        "",
        "## Host Environment",
        "",
        "| Property | Value |",
        "| :--- | :--- |",
        f"| OS | {env.get('os', 'unknown')} |",
        f"| Architecture | {env.get('architecture', 'unknown')} |",
        f"| Processor | {env.get('processor', 'unknown')} |",
        (
            f"| CPU Cores | {env.get('physical_cores', '?')} physical / "
            f"{env.get('logical_cores', '?')} logical |"
        ),
        f"| Python | {env.get('python_version', 'unknown')} |",
        f"| ONNX Runtime | {env.get('onnxruntime_version', 'unknown')} |",
        f"| NumPy | {env.get('numpy_version', 'unknown')} |",
        "",
    ]
    return "\n".join(lines)


def export_markdown_report(report: ComparisonReport, output_path: Path) -> Path:
    """Writes the benchmark comparison report to a Markdown file.

    Args:
        report: Completed comparison report.
        output_path: Destination `.md` file path.

    Returns:
        Path to the written Markdown file.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(format_markdown_report(report), encoding="utf-8")
    return output_path


def export_reports(
    report: ComparisonReport,
    output_dir: Path,
    base_filename: str = DEFAULT_REPORT_BASENAME,
) -> tuple[Path, Path]:
    """Exports both JSON and Markdown benchmark reports into `output_dir`.

    Args:
        report: Completed comparison report.
        output_dir: Directory where report files will be saved.
        base_filename: Filename stem without extension.

    Returns:
        Tuple of `(json_path, markdown_path)`.
    """
    json_path = export_json_report(report, output_dir / f"{base_filename}.json")
    markdown_path = export_markdown_report(report, output_dir / f"{base_filename}.md")
    return json_path, markdown_path