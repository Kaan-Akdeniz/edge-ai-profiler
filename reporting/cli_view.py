"""Terminal formatting utilities for FP32 vs INT8 benchmark comparison reports."""

from profiler.schemas import ComparisonReport

METRIC_COL_WIDTH = 30
VALUE_COL_WIDTH = 18
PERCENT_SCALE = 100.0


def _build_separator(char: str = "-") -> str:
    return (
        f"+{char * (METRIC_COL_WIDTH + 2)}"
        f"+{char * (VALUE_COL_WIDTH + 2)}"
        f"+{char * (VALUE_COL_WIDTH + 2)}+"
    )


def _format_row(label: str, fp32_value: str, int8_value: str) -> str:
    return (
        f"| {label:<{METRIC_COL_WIDTH}} "
        f"| {fp32_value:>{VALUE_COL_WIDTH}} "
        f"| {int8_value:>{VALUE_COL_WIDTH}} |"
    )


def format_comparison_report(report: ComparisonReport) -> str:
    """Formats a `ComparisonReport` as an ASCII table and trade-off summary.

    Args:
        report: Completed FP32 vs INT8 benchmark report.

    Returns:
        Multi-line string suitable for terminal display.
    """
    fp32 = report.fp32_result
    int8 = report.int8_result
    tradeoff = report.tradeoff
    cfg = report.benchmark_config
    env = report.environment

    rows = [
        ("Model Name", fp32.model_name, int8.model_name),
        ("File Size (MB)", f"{fp32.file_size_mb:.2f}", f"{int8.file_size_mb:.2f}"),
        (
            "Accuracy (%)",
            f"{fp32.accuracy * PERCENT_SCALE:.2f}%",
            f"{int8.accuracy * PERCENT_SCALE:.2f}%",
        ),
        ("Latency Mean (ms)", f"{fp32.latency.mean_ms:.3f}", f"{int8.latency.mean_ms:.3f}"),
        ("Latency p50 / Median (ms)", f"{fp32.latency.p50_ms:.3f}", f"{int8.latency.p50_ms:.3f}"),
        ("Latency p95 (ms)", f"{fp32.latency.p95_ms:.3f}", f"{int8.latency.p95_ms:.3f}"),
        ("Latency Min (ms)", f"{fp32.latency.min_ms:.3f}", f"{int8.latency.min_ms:.3f}"),
        ("Latency Max (ms)", f"{fp32.latency.max_ms:.3f}", f"{int8.latency.max_ms:.3f}"),
        (
            "Throughput (samples/s)",
            f"{fp32.throughput_samples_per_sec:,.1f}",
            f"{int8.throughput_samples_per_sec:,.1f}",
        ),
        (
            "Peak RSS (MB)",
            f"{fp32.resources.peak_rss_mb:.2f}",
            f"{int8.resources.peak_rss_mb:.2f}",
        ),
        (
            "RSS Delta (MB)",
            f"{fp32.resources.rss_delta_mb:.2f}",
            f"{int8.resources.rss_delta_mb:.2f}",
        ),
        (
            "Avg CPU Usage (%)",
            f"{fp32.resources.avg_cpu_percent:.1f}%",
            f"{int8.resources.avg_cpu_percent:.1f}%",
        ),
    ]

    threads_label = (
        str(cfg.intra_op_num_threads)
        if cfg.intra_op_num_threads is not None
        else "auto"
    )
    accuracy_delta_pp = tradeoff.accuracy_delta * PERCENT_SCALE

    # ASCII borders avoid UnicodeEncodeError on legacy Windows console encodings.
    lines = [
        "",
        "=== Edge AI Quantization Benchmark Report (CPU) ===",
        f"Timestamp (UTC) : {report.timestamp_utc}",
        (
            f"Run Config      : warmup={cfg.warmup_runs}, runs={cfg.benchmark_runs}, "
            f"batch_size={cfg.batch_size}, threads={threads_label}, "
            f"test_samples={report.test_sample_count}"
        ),
        "",
        _build_separator("="),
        _format_row("Metric", f"{fp32.precision} (Baseline)", f"{int8.precision} (Quantized)"),
        _build_separator("="),
        *[_format_row(label, left, right) for label, left, right in rows],
        _build_separator("-"),
        "",
        "--- Trade-off Summary (INT8 vs FP32) ---",
        f"  Size Reduction        : {tradeoff.size_reduction_percent:+.2f}%",
        f"  Speedup (Mean)        : {tradeoff.speedup_mean_ratio:.2f}x",
        f"  Speedup (p95)         : {tradeoff.speedup_p95_ratio:.2f}x",
        f"  Accuracy Delta        : {tradeoff.accuracy_delta:+.4f} ({accuracy_delta_pp:+.2f} pp)",
        f"  Peak RSS Delta        : {tradeoff.peak_rss_delta_mb:+.2f} MB",
        "",
        "--- Host Environment ---",
        f"  OS / Arch             : {env.get('os', 'unknown')} ({env.get('architecture', 'unknown')})",
        (
            f"  CPU Cores             : {env.get('physical_cores', '?')} physical / "
            f"{env.get('logical_cores', '?')} logical"
        ),
        (
            f"  Runtime               : Python {env.get('python_version', '?')} | "
            f"ONNX Runtime {env.get('onnxruntime_version', '?')} | "
            f"NumPy {env.get('numpy_version', '?')}"
        ),
        "",
    ]
    return "\n".join(lines)


def print_comparison_report(report: ComparisonReport) -> None:
    """Prints the formatted benchmark comparison report to stdout."""
    print(format_comparison_report(report))