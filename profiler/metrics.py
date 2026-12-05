"""Metric calculations and process-level resource monitoring for benchmarking."""

from pathlib import Path

import numpy as np
import psutil

from profiler.schemas import (
    LatencyStats,
    ModelBenchmarkResult,
    ResourceStats,
    TradeoffSummary,
)

BYTES_PER_MEGABYTE = 1024 * 1024
PERCENTILE_P50 = 50.0
PERCENTILE_P95 = 95.0


def calculate_file_size_mb(file_path: Path) -> float:
    """Returns the size of a file in megabytes (MiB).

    Args:
        file_path: Path to the target file.

    Returns:
        File size in MiB.

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    return file_path.stat().st_size / BYTES_PER_MEGABYTE


def compute_latency_stats(latencies_ms: list[float]) -> LatencyStats:
    """Computes mean, p50, p95, min, and max latency statistics.

    Args:
        latencies_ms: Non-empty list of measured latencies in milliseconds.

    Returns:
        LatencyStats summarizing the latency distribution.

    Raises:
        ValueError: If `latencies_ms` is empty or contains negative durations.
    """
    if not latencies_ms:
        raise ValueError("latencies_ms cannot be empty.")

    values = np.asarray(latencies_ms, dtype=np.float64)
    if np.any(values < 0.0):
        raise ValueError("Latency measurements cannot be negative.")

    return LatencyStats(
        mean_ms=float(np.mean(values)),
        p50_ms=float(np.percentile(values, PERCENTILE_P50)),
        p95_ms=float(np.percentile(values, PERCENTILE_P95)),
        min_ms=float(np.min(values)),
        max_ms=float(np.max(values)),
    )


def compute_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Computes classification accuracy in the [0.0, 1.0] range.

    Args:
        y_true: Ground-truth class labels.
        y_pred: Predicted class labels.

    Returns:
        Fraction of correctly predicted samples.

    Raises:
        ValueError: If inputs are empty or have mismatched lengths.
    """
    true_flat = np.asarray(y_true).reshape(-1)
    pred_flat = np.asarray(y_pred).reshape(-1)

    if true_flat.size == 0 or pred_flat.size == 0:
        raise ValueError("Label arrays cannot be empty.")
    if true_flat.shape != pred_flat.shape:
        raise ValueError(
            f"Label length mismatch: y_true={true_flat.size}, y_pred={pred_flat.size}."
        )

    return float(np.mean(true_flat == pred_flat))


def compute_throughput(total_samples: int, total_time_sec: float) -> float:
    """Computes inference throughput in samples per second.

    Args:
        total_samples: Total number of processed samples.
        total_time_sec: Total elapsed inference duration in seconds.

    Returns:
        Samples processed per second.

    Raises:
        ValueError: If `total_samples` is negative or `total_time_sec` is not positive.
    """
    if total_samples < 0:
        raise ValueError("total_samples cannot be negative.")
    if total_time_sec <= 0.0:
        raise ValueError("total_time_sec must be strictly positive.")
    return total_samples / total_time_sec


def compute_tradeoff_summary(
    fp32: ModelBenchmarkResult,
    int8: ModelBenchmarkResult,
) -> TradeoffSummary:
    """Compares INT8 benchmark results against the FP32 baseline.

    Args:
        fp32: Baseline FP32 benchmark result.
        int8: Quantized INT8 benchmark result.

    Returns:
        TradeoffSummary containing size reduction, speedup ratios, and accuracy/RAM deltas.

    Raises:
        ValueError: If baseline size or INT8 latency values are non-positive.
    """
    if fp32.file_size_mb <= 0.0:
        raise ValueError("FP32 file_size_mb must be positive.")
    if int8.latency.mean_ms <= 0.0 or int8.latency.p95_ms <= 0.0:
        raise ValueError("INT8 latency measurements must be positive.")

    size_reduction_percent = (
        (fp32.file_size_mb - int8.file_size_mb) / fp32.file_size_mb
    ) * 100.0
    speedup_mean_ratio = fp32.latency.mean_ms / int8.latency.mean_ms
    speedup_p95_ratio = fp32.latency.p95_ms / int8.latency.p95_ms
    accuracy_delta = int8.accuracy - fp32.accuracy
    peak_rss_delta_mb = int8.resources.peak_rss_mb - fp32.resources.peak_rss_mb

    return TradeoffSummary(
        size_reduction_percent=size_reduction_percent,
        speedup_mean_ratio=speedup_mean_ratio,
        speedup_p95_ratio=speedup_p95_ratio,
        accuracy_delta=accuracy_delta,
        peak_rss_delta_mb=peak_rss_delta_mb,
    )


class ProcessResourceMonitor:
    """Tracks resident memory (RSS) and normalized CPU usage of the current process."""

    def __init__(self) -> None:
        self._process = psutil.Process()
        self._logical_cores = max(psutil.cpu_count(logical=True) or 1, 1)
        self._baseline_rss_mb = 0.0
        self._peak_rss_mb = 0.0
        self._started = False

    def _current_rss_mb(self) -> float:
        return self._process.memory_info().rss / BYTES_PER_MEGABYTE

    def start(self) -> None:
        """Captures baseline RSS and primes the psutil CPU usage counter."""
        self._baseline_rss_mb = self._current_rss_mb()
        self._peak_rss_mb = self._baseline_rss_mb
        # First non-blocking cpu_percent call returns 0.0 and establishes the measurement window.
        self._process.cpu_percent(interval=None)
        self._started = True

    def record_sample(self) -> None:
        """Updates peak RSS if current memory usage exceeds the recorded maximum."""
        if not self._started:
            raise RuntimeError("ProcessResourceMonitor.start() must be called first.")
        current_rss = self._current_rss_mb()
        if current_rss > self._peak_rss_mb:
            self._peak_rss_mb = current_rss

    def stop(self) -> ResourceStats:
        """Finalizes resource sampling and returns memory and CPU metrics.

        Returns:
            ResourceStats recorded between `start()` and `stop()`.

        Raises:
            RuntimeError: If `stop()` is called before `start()`.
        """
        if not self._started:
            raise RuntimeError("ProcessResourceMonitor.start() must be called first.")

        self.record_sample()
        raw_cpu_percent = self._process.cpu_percent(interval=None)
        # Divide by logical cores so values reflect 0-100% of total machine CPU capacity.
        normalized_cpu = min(max(raw_cpu_percent / self._logical_cores, 0.0), 100.0)
        rss_delta_mb = max(self._peak_rss_mb - self._baseline_rss_mb, 0.0)
        self._started = False

        return ResourceStats(
            peak_rss_mb=self._peak_rss_mb,
            rss_delta_mb=rss_delta_mb,
            avg_cpu_percent=normalized_cpu,
        )