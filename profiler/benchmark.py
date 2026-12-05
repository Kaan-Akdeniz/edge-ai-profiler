"""Orchestrates warm-up, timed CPU inference runs, and FP32 vs INT8 comparisons."""

from datetime import datetime, timezone
import gc
from pathlib import Path
import platform
import time

import numpy as np
import onnxruntime as ort
import psutil

from profiler.metrics import (
    ProcessResourceMonitor,
    calculate_file_size_mb,
    compute_accuracy,
    compute_latency_stats,
    compute_throughput,
    compute_tradeoff_summary,
)
from profiler.schemas import (
    BenchmarkConfig,
    ComparisonReport,
    ModelArtifacts,
    ModelBenchmarkResult,
)
from runners.onnx_runner import OnnxCpuRunner

MS_PER_SECOND = 1000.0
MIN_ELAPSED_SECONDS = 1e-9
PRECISION_FP32 = "FP32"
PRECISION_INT8 = "INT8"


def collect_environment_info() -> dict[str, str]:
    """Collects host hardware and runtime metadata for benchmark reproducibility."""
    logical_cores = psutil.cpu_count(logical=True) or 1
    physical_cores = psutil.cpu_count(logical=False) or logical_cores

    return {
        "os": platform.platform(),
        "architecture": platform.machine() or "unknown",
        "processor": platform.processor() or "unknown",
        "physical_cores": str(physical_cores),
        "logical_cores": str(logical_cores),
        "python_version": platform.python_version(),
        "onnxruntime_version": ort.__version__,
        "numpy_version": np.__version__,
    }


def _validate_test_data(test_features: np.ndarray, test_labels: np.ndarray) -> None:
    if test_features.ndim == 0 or test_features.shape[0] == 0:
        raise ValueError("test_features cannot be empty.")
    if test_labels.ndim == 0 or test_labels.shape[0] == 0:
        raise ValueError("test_labels cannot be empty.")
    if test_features.shape[0] != test_labels.shape[0]:
        raise ValueError(
            "Sample count mismatch between test_features "
            f"({test_features.shape[0]}) and test_labels ({test_labels.shape[0]})."
        )


def _prepare_uniform_batches(
    features: np.ndarray,
    batch_size: int,
) -> tuple[list[np.ndarray], int]:
    sample_count = features.shape[0]
    effective_batch_size = min(batch_size, sample_count)
    full_batch_count = sample_count // effective_batch_size

    batches = [
        np.ascontiguousarray(
            features[idx * effective_batch_size : (idx + 1) * effective_batch_size],
            dtype=np.float32,
        )
        for idx in range(full_batch_count)
    ]
    return batches, effective_batch_size


def benchmark_single_model(
    model_path: Path,
    model_name: str,
    precision: str,
    test_features: np.ndarray,
    test_labels: np.ndarray,
    config: BenchmarkConfig,
    input_name: str | None = None,
    output_name: str | None = None,
) -> ModelBenchmarkResult:
    """Profiles latency, throughput, memory/CPU usage, and accuracy for one model.

    Args:
        model_path: Path to the ONNX model file.
        model_name: Human-readable model identifier for reporting.
        precision: Precision label (for example, `FP32` or `INT8`).
        test_features: Fixed test feature array.
        test_labels: Ground-truth class labels matching `test_features`.
        config: Warm-up, timed run count, batch size, and thread settings.
        input_name: Optional input tensor name override.
        output_name: Optional output tensor name override.

    Returns:
        ModelBenchmarkResult containing all collected performance and quality metrics.
    """
    _validate_test_data(test_features, test_labels)
    batches, effective_batch_size = _prepare_uniform_batches(
        test_features, config.batch_size
    )

    gc.collect()
    monitor = ProcessResourceMonitor()
    monitor.start()

    runner = OnnxCpuRunner(
        model_path=model_path,
        input_name=input_name,
        output_name=output_name,
        intra_op_num_threads=config.intra_op_num_threads,
    )
    monitor.record_sample()

    batch_count = len(batches)
    for warmup_idx in range(config.warmup_runs):
        runner.predict_batch(batches[warmup_idx % batch_count])

    latencies_ms: list[float] = []
    for run_idx in range(config.benchmark_runs):
        batch = batches[run_idx % batch_count]
        start_time = time.perf_counter()
        runner.predict_batch(batch)
        elapsed_ms = (time.perf_counter() - start_time) * MS_PER_SECOND
        latencies_ms.append(elapsed_ms)
        # Sample RSS outside the timed window so psutil calls never skew latency measurements.
        monitor.record_sample()

    resources = monitor.stop()

    predictions = runner.predict_classes(
        features=test_features,
        batch_size=config.batch_size,
    )
    accuracy = compute_accuracy(y_true=test_labels, y_pred=predictions)
    latency_stats = compute_latency_stats(latencies_ms)
    file_size_mb = calculate_file_size_mb(model_path)

    total_timed_samples = effective_batch_size * config.benchmark_runs
    total_elapsed_sec = max(sum(latencies_ms) / MS_PER_SECOND, MIN_ELAPSED_SECONDS)
    throughput = compute_throughput(total_timed_samples, total_elapsed_sec)

    del runner
    gc.collect()

    return ModelBenchmarkResult(
        model_name=model_name,
        precision=precision,
        model_path=model_path,
        file_size_mb=file_size_mb,
        accuracy=accuracy,
        throughput_samples_per_sec=throughput,
        latency=latency_stats,
        resources=resources,
    )


def run_comparison_benchmark(
    fp32_path: Path,
    int8_path: Path,
    test_features: np.ndarray,
    test_labels: np.ndarray,
    config: BenchmarkConfig | None = None,
    fp32_model_name: str = "mlp_fp32",
    int8_model_name: str = "mlp_int8",
    input_name: str | None = None,
    output_name: str | None = None,
) -> ComparisonReport:
    """Runs an end-to-end FP32 vs INT8 benchmark on the same fixed test dataset.

    Args:
        fp32_path: Path to the baseline FP32 ONNX model.
        int8_path: Path to the quantized INT8 ONNX model.
        test_features: Shared test feature array.
        test_labels: Ground-truth labels matching `test_features`.
        config: Benchmark execution configuration. Uses defaults if None.
        fp32_model_name: Display name for the FP32 model.
        int8_model_name: Display name for the INT8 model.
        input_name: Optional input tensor name override.
        output_name: Optional output tensor name override.

    Returns:
        ComparisonReport containing per-model results, trade-off summary, and host info.
    """
    _validate_test_data(test_features, test_labels)
    active_config = config or BenchmarkConfig()

    fp32_result = benchmark_single_model(
        model_path=fp32_path,
        model_name=fp32_model_name,
        precision=PRECISION_FP32,
        test_features=test_features,
        test_labels=test_labels,
        config=active_config,
        input_name=input_name,
        output_name=output_name,
    )

    gc.collect()

    int8_result = benchmark_single_model(
        model_path=int8_path,
        model_name=int8_model_name,
        precision=PRECISION_INT8,
        test_features=test_features,
        test_labels=test_labels,
        config=active_config,
        input_name=input_name,
        output_name=output_name,
    )

    tradeoff = compute_tradeoff_summary(fp32=fp32_result, int8=int8_result)
    timestamp_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")

    return ComparisonReport(
        fp32_result=fp32_result,
        int8_result=int8_result,
        tradeoff=tradeoff,
        benchmark_config=active_config,
        test_sample_count=int(test_features.shape[0]),
        environment=collect_environment_info(),
        timestamp_utc=timestamp_utc,
    )


def run_artifacts_benchmark(
    artifacts: ModelArtifacts,
    config: BenchmarkConfig | None = None,
) -> ComparisonReport:
    """Loads persisted test arrays from `ModelArtifacts` and runs the comparison.

    Args:
        artifacts: Paths and tensor names produced by `build_models_and_dataset`.
        config: Benchmark execution configuration. Uses defaults if None.

    Returns:
        ComparisonReport for the generated FP32 and INT8 models.
    """
    test_features = np.load(artifacts.test_features_path)
    test_labels = np.load(artifacts.test_labels_path)

    return run_comparison_benchmark(
        fp32_path=artifacts.fp32_path,
        int8_path=artifacts.int8_path,
        test_features=test_features,
        test_labels=test_labels,
        config=config,
        fp32_model_name=artifacts.fp32_path.stem,
        int8_model_name=artifacts.int8_path.stem,
        input_name=artifacts.input_name,
        output_name=artifacts.output_name,
    )