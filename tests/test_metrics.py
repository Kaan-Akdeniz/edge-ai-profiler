"""Unit tests for metric calculations and process resource monitoring."""

from pathlib import Path

import numpy as np
import pytest

from profiler.metrics import (
    BYTES_PER_MEGABYTE,
    ProcessResourceMonitor,
    calculate_file_size_mb,
    compute_accuracy,
    compute_latency_stats,
    compute_throughput,
    compute_tradeoff_summary,
)
from profiler.schemas import LatencyStats, ModelBenchmarkResult, ResourceStats


def _make_benchmark_result(
    precision: str,
    file_size_mb: float,
    accuracy: float,
    mean_ms: float,
    p95_ms: float,
    peak_rss_mb: float,
) -> ModelBenchmarkResult:
    return ModelBenchmarkResult(
        model_name=f"model_{precision.lower()}",
        precision=precision,
        model_path=Path(f"models/model_{precision.lower()}.onnx"),
        file_size_mb=file_size_mb,
        accuracy=accuracy,
        throughput_samples_per_sec=1000.0,
        latency=LatencyStats(
            mean_ms=mean_ms,
            p50_ms=mean_ms,
            p95_ms=p95_ms,
            min_ms=mean_ms * 0.8,
            max_ms=p95_ms * 1.1,
        ),
        resources=ResourceStats(
            peak_rss_mb=peak_rss_mb,
            rss_delta_mb=5.0,
            avg_cpu_percent=25.0,
        ),
    )


def test_calculate_file_size_mb(tmp_path: Path) -> None:
    sample_file = tmp_path / "payload.bin"
    sample_file.write_bytes(b"\x00" * (BYTES_PER_MEGABYTE // 2))

    assert calculate_file_size_mb(sample_file) == pytest.approx(0.5)


def test_calculate_file_size_mb_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        calculate_file_size_mb(tmp_path / "nonexistent.onnx")


def test_compute_latency_stats_distribution() -> None:
    latencies = [1.0, 2.0, 3.0, 4.0, 10.0]
    stats = compute_latency_stats(latencies)

    assert stats.mean_ms == pytest.approx(4.0)
    assert stats.p50_ms == pytest.approx(3.0)
    assert stats.p95_ms == pytest.approx(8.8)
    assert stats.min_ms == pytest.approx(1.0)
    assert stats.max_ms == pytest.approx(10.0)


def test_compute_latency_stats_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="cannot be empty"):
        compute_latency_stats([])

    with pytest.raises(ValueError, match="cannot be negative"):
        compute_latency_stats([1.2, -0.5, 2.0])


def test_compute_accuracy_and_validation() -> None:
    y_true = np.array([0, 1, 2, 3, 1], dtype=np.int64)
    y_pred = np.array([0, 1, 0, 3, 1], dtype=np.int64)

    assert compute_accuracy(y_true, y_pred) == pytest.approx(0.8)

    with pytest.raises(ValueError, match="cannot be empty"):
        compute_accuracy(np.array([]), np.array([]))

    with pytest.raises(ValueError, match="mismatch"):
        compute_accuracy(np.array([0, 1]), np.array([0, 1, 2]))


def test_compute_throughput_and_validation() -> None:
    assert compute_throughput(total_samples=640, total_time_sec=2.0) == pytest.approx(
        320.0
    )

    with pytest.raises(ValueError, match="cannot be negative"):
        compute_throughput(total_samples=-1, total_time_sec=1.0)

    with pytest.raises(ValueError, match="strictly positive"):
        compute_throughput(total_samples=100, total_time_sec=0.0)


def test_compute_tradeoff_summary_deltas() -> None:
    fp32 = _make_benchmark_result(
        precision="FP32",
        file_size_mb=4.0,
        accuracy=0.80,
        mean_ms=2.0,
        p95_ms=3.0,
        peak_rss_mb=120.0,
    )
    int8 = _make_benchmark_result(
        precision="INT8",
        file_size_mb=1.0,
        accuracy=0.79,
        mean_ms=1.0,
        p95_ms=1.5,
        peak_rss_mb=110.0,
    )

    summary = compute_tradeoff_summary(fp32=fp32, int8=int8)

    assert summary.size_reduction_percent == pytest.approx(75.0)
    assert summary.speedup_mean_ratio == pytest.approx(2.0)
    assert summary.speedup_p95_ratio == pytest.approx(2.0)
    assert summary.accuracy_delta == pytest.approx(-0.01)
    assert summary.peak_rss_delta_mb == pytest.approx(-10.0)


def test_process_resource_monitor_lifecycle() -> None:
    monitor = ProcessResourceMonitor()

    with pytest.raises(RuntimeError):
        monitor.record_sample()
    with pytest.raises(RuntimeError):
        monitor.stop()

    monitor.start()
    monitor.record_sample()
    stats = monitor.stop()

    assert stats.peak_rss_mb > 0.0
    assert stats.rss_delta_mb >= 0.0
    assert 0.0 <= stats.avg_cpu_percent <= 100.0