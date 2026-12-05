"""Unit tests for deterministic FP32 model creation and INT8 quantization."""

import os
from pathlib import Path

import numpy as np
import pytest

from profiler.schemas import ModelConfig
from runners.model_builder import build_models_and_dataset, quantize_fp32_to_int8
from runners.onnx_runner import OnnxCpuRunner

FAST_TEST_CONFIG = ModelConfig(
    n_samples=150,
    n_features=16,
    n_classes=4,
    hidden_layers=(64, 32),
    test_size=0.2,
    max_iter=5,
    random_seed=42,
)


def test_build_models_and_dataset_creates_quantized_artifacts(tmp_path: Path) -> None:
    artifacts = build_models_and_dataset(
        models_dir=tmp_path,
        config=FAST_TEST_CONFIG,
        force_rebuild=True,
    )

    assert artifacts.fp32_path.exists()
    assert artifacts.int8_path.exists()
    assert artifacts.test_features_path.exists()
    assert artifacts.test_labels_path.exists()
    assert artifacts.int8_path.stat().st_size < artifacts.fp32_path.stat().st_size

    features = np.load(artifacts.test_features_path)
    labels = np.load(artifacts.test_labels_path)
    assert features.shape == (30, FAST_TEST_CONFIG.n_features)
    assert labels.shape == (30,)

    fp32_runner = OnnxCpuRunner(artifacts.fp32_path)
    int8_runner = OnnxCpuRunner(artifacts.int8_path)
    assert fp32_runner.predict_classes(features, batch_size=16).shape == (30,)
    assert int8_runner.predict_classes(features, batch_size=16).shape == (30,)


def test_build_models_and_dataset_reuses_cache_without_rebuild(tmp_path: Path) -> None:
    artifacts = build_models_and_dataset(
        models_dir=tmp_path,
        config=FAST_TEST_CONFIG,
        force_rebuild=True,
    )
    sentinel_time = 1_700_000_000
    os.utime(artifacts.fp32_path, (sentinel_time, sentinel_time))

    build_models_and_dataset(
        models_dir=tmp_path,
        config=FAST_TEST_CONFIG,
        force_rebuild=False,
    )
    assert int(artifacts.fp32_path.stat().st_mtime) == sentinel_time

    build_models_and_dataset(
        models_dir=tmp_path,
        config=FAST_TEST_CONFIG,
        force_rebuild=True,
    )
    assert int(artifacts.fp32_path.stat().st_mtime) != sentinel_time


def test_build_models_and_dataset_is_deterministic(tmp_path: Path) -> None:
    dir_a = tmp_path / "run_a"
    dir_b = tmp_path / "run_b"

    artifacts_a = build_models_and_dataset(dir_a, config=FAST_TEST_CONFIG, force_rebuild=True)
    artifacts_b = build_models_and_dataset(dir_b, config=FAST_TEST_CONFIG, force_rebuild=True)

    features_a = np.load(artifacts_a.test_features_path)
    features_b = np.load(artifacts_b.test_features_path)
    labels_a = np.load(artifacts_a.test_labels_path)
    labels_b = np.load(artifacts_b.test_labels_path)

    assert np.array_equal(features_a, features_b)
    assert np.array_equal(labels_a, labels_b)

    logits_a = OnnxCpuRunner(artifacts_a.fp32_path).predict_dataset(features_a, batch_size=16)
    logits_b = OnnxCpuRunner(artifacts_b.fp32_path).predict_dataset(features_b, batch_size=16)
    assert np.allclose(logits_a, logits_b, atol=1e-5)


def test_quantize_fp32_to_int8_missing_source_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        quantize_fp32_to_int8(
            fp32_path=tmp_path / "missing.onnx",
            int8_path=tmp_path / "out.onnx",
        )


def test_model_config_validation() -> None:
    with pytest.raises(ValueError, match="n_samples"):
        ModelConfig(n_samples=10)
    with pytest.raises(ValueError, match="n_classes"):
        ModelConfig(n_classes=2)
    with pytest.raises(ValueError, match="test_size"):
        ModelConfig(test_size=1.0)