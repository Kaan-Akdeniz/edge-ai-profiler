"""Data schemas and configuration models for Edge AI profiling."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelConfig:
    """Configuration for local FP32 model training and dataset generation."""

    n_samples: int = 2500
    n_features: int = 64
    n_classes: int = 10
    hidden_layers: tuple[int, ...] = (1024, 512, 256)
    test_size: float = 0.2
    max_iter: int = 15
    random_seed: int = 42

    def __post_init__(self) -> None:
        if self.n_samples < 100:
            raise ValueError("n_samples must be at least 100.")
        if self.n_features < 4:
            raise ValueError("n_features must be at least 4.")
        if self.n_classes < 3:
            raise ValueError("n_classes must be at least 3 for multi-class logit export.")
        if not self.hidden_layers or any(size <= 0 for size in self.hidden_layers):
            raise ValueError("hidden_layers must contain positive integers.")
        if not 0.0 < self.test_size < 1.0:
            raise ValueError("test_size must be strictly between 0 and 1.")
        if self.max_iter <= 0:
            raise ValueError("max_iter must be a positive integer.")


@dataclass(frozen=True)
class ModelArtifacts:
    """File paths and tensor metadata for generated ONNX models and test data."""

    fp32_path: Path
    int8_path: Path
    test_features_path: Path
    test_labels_path: Path
    input_name: str
    output_name: str


@dataclass(frozen=True)
class BenchmarkConfig:
    """Execution settings for warm-up and timed inference runs."""

    warmup_runs: int = 10
    benchmark_runs: int = 50
    batch_size: int = 64
    intra_op_num_threads: int | None = None

    def __post_init__(self) -> None:
        if self.warmup_runs < 0:
            raise ValueError("warmup_runs cannot be negative.")
        if self.benchmark_runs <= 0:
            raise ValueError("benchmark_runs must be a positive integer.")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be a positive integer.")
        if self.intra_op_num_threads is not None and self.intra_op_num_threads <= 0:
            raise ValueError("intra_op_num_threads must be positive when provided.")


@dataclass(frozen=True)
class LatencyStats:
    """Summary latency statistics in milliseconds."""

    mean_ms: float
    p50_ms: float
    p95_ms: float
    min_ms: float
    max_ms: float


@dataclass(frozen=True)
class ResourceStats:
    """Process-level memory and CPU usage statistics during benchmarking."""

    peak_rss_mb: float
    rss_delta_mb: float
    avg_cpu_percent: float


@dataclass(frozen=True)
class ModelBenchmarkResult:
    """Complete benchmark result for a single ONNX model."""

    model_name: str
    precision: str
    model_path: Path
    file_size_mb: float
    accuracy: float
    throughput_samples_per_sec: float
    latency: LatencyStats
    resources: ResourceStats


@dataclass(frozen=True)
class TradeoffSummary:
    """Quantization trade-off deltas comparing INT8 against the FP32 baseline."""

    size_reduction_percent: float
    speedup_mean_ratio: float
    speedup_p95_ratio: float
    accuracy_delta: float
    peak_rss_delta_mb: float


@dataclass(frozen=True)
class ComparisonReport:
    """End-to-end FP32 vs INT8 benchmark comparison payload."""

    fp32_result: ModelBenchmarkResult
    int8_result: ModelBenchmarkResult
    tradeoff: TradeoffSummary
    benchmark_config: BenchmarkConfig
    test_sample_count: int
    environment: dict[str, str]
    timestamp_utc: str