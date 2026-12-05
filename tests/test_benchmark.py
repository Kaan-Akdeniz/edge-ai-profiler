"""End-to-end tests for CPU benchmarking, report exports, and CLI execution."""

import json
from pathlib import Path

import pytest

import main
from profiler.benchmark import run_artifacts_benchmark
from profiler.schemas import BenchmarkConfig, ModelArtifacts, ModelConfig
from reporting.cli_view import format_comparison_report
from reporting.exporters import export_reports
from runners.model_builder import build_models_and_dataset

E2E_MODEL_CONFIG = ModelConfig(
    n_samples=180,
    n_features=16,
    n_classes=4,
    hidden_layers=(64, 32),
    test_size=0.2,
    max_iter=5,
    random_seed=7,
)


@pytest.fixture()
def sample_artifacts(tmp_path: Path) -> ModelArtifacts:
    return build_models_and_dataset(
        models_dir=tmp_path / "models",
        config=E2E_MODEL_CONFIG,
        force_rebuild=True,
    )


def test_run_artifacts_benchmark_end_to_end(sample_artifacts: ModelArtifacts) -> None:
    config = BenchmarkConfig(
        warmup_runs=2,
        benchmark_runs=6,
        batch_size=16,
        intra_op_num_threads=1,
    )
    report = run_artifacts_benchmark(artifacts=sample_artifacts, config=config)

    assert report.test_sample_count == 36
    assert report.fp32_result.precision == "FP32"
    assert report.int8_result.precision == "INT8"
    assert 0.0 <= report.fp32_result.accuracy <= 1.0
    assert 0.0 <= report.int8_result.accuracy <= 1.0
    assert report.tradeoff.size_reduction_percent > 0.0

    for result in (report.fp32_result, report.int8_result):
        assert result.latency.min_ms <= result.latency.p50_ms <= result.latency.p95_ms
        assert result.latency.p95_ms <= result.latency.max_ms
        assert result.throughput_samples_per_sec > 0.0

    assert "python_version" in report.environment
    assert "onnxruntime_version" in report.environment


def test_export_reports_json_and_markdown(
    sample_artifacts: ModelArtifacts,
    tmp_path: Path,
) -> None:
    config = BenchmarkConfig(warmup_runs=1, benchmark_runs=4, batch_size=16)
    report = run_artifacts_benchmark(artifacts=sample_artifacts, config=config)

    json_path, markdown_path = export_reports(
        report=report,
        output_dir=tmp_path / "reports",
        base_filename="e2e_report",
    )

    assert json_path.exists()
    assert markdown_path.exists()

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["fp32_result"]["precision"] == "FP32"
    assert payload["int8_result"]["precision"] == "INT8"
    assert payload["test_sample_count"] == 36
    assert "size_reduction_percent" in payload["tradeoff"]

    markdown_text = markdown_path.read_text(encoding="utf-8")
    assert "# Edge AI Quantization Benchmark Report" in markdown_text
    assert "## Quantization Trade-off Summary (INT8 vs FP32)" in markdown_text
    assert "## Host Environment" in markdown_text

    cli_text = format_comparison_report(report)
    assert "=== Edge AI Quantization Benchmark Report (CPU) ===" in cli_text
    assert "--- Trade-off Summary (INT8 vs FP32) ---" in cli_text


def test_run_cli_custom_models_and_exports(
    sample_artifacts: ModelArtifacts,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    reports_dir = tmp_path / "cli_reports"
    exit_code = main.run_cli(
        [
            "--fp32-model",
            str(sample_artifacts.fp32_path),
            "--int8-model",
            str(sample_artifacts.int8_path),
            "--test-features",
            str(sample_artifacts.test_features_path),
            "--test-labels",
            str(sample_artifacts.test_labels_path),
            "--output-dir",
            str(reports_dir),
            "--report-name",
            "custom_check",
            "--warmup-runs",
            "1",
            "--runs",
            "4",
            "--batch-size",
            "16",
            "--threads",
            "1",
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 0
    assert "Edge AI Quantization Benchmark Report (CPU)" in captured.out
    assert (reports_dir / "custom_check.json").exists()
    assert (reports_dir / "custom_check.md").exists()


def test_run_cli_partial_custom_args_returns_error(
    sample_artifacts: ModelArtifacts,
    capsys: pytest.CaptureFixture[str],
) -> None:
    exit_code = main.run_cli(
        [
            "--fp32-model",
            str(sample_artifacts.fp32_path),
            "--no-export",
        ]
    )

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "Custom model mode requires all four options" in captured.err