"""Builds deterministic FP32 ONNX models and quantizes them to INT8 on CPU."""

from pathlib import Path
import warnings

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnxruntime.quantization import QuantType, quantize_dynamic
from sklearn.datasets import make_classification
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from profiler.schemas import ModelArtifacts, ModelConfig

INPUT_TENSOR_NAME = "input"
OUTPUT_TENSOR_NAME = "logits"
ONNX_OPSET_VERSION = 17
ONNX_IR_VERSION = 9
MLP_BATCH_SIZE = 128

FP32_MODEL_FILENAME = "mlp_fp32.onnx"
INT8_MODEL_FILENAME = "mlp_int8.onnx"
TEST_FEATURES_FILENAME = "test_features.npy"
TEST_LABELS_FILENAME = "test_labels.npy"


def _generate_dataset(
    config: ModelConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_informative = min(
        config.n_features,
        max(config.n_classes, config.n_features // 2),
    )
    n_redundant = min(config.n_features - n_informative, config.n_features // 8)

    features, labels = make_classification(
        n_samples=config.n_samples,
        n_features=config.n_features,
        n_informative=n_informative,
        n_redundant=n_redundant,
        n_classes=config.n_classes,
        n_clusters_per_class=1,
        random_state=config.random_seed,
    )

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=config.test_size,
        random_state=config.random_seed,
        stratify=labels,
    )

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train).astype(np.float32)
    x_test_scaled = scaler.transform(x_test).astype(np.float32)
    return (
        x_train_scaled,
        x_test_scaled,
        y_train.astype(np.int64),
        y_test.astype(np.int64),
    )


def _train_mlp(
    x_train: np.ndarray,
    y_train: np.ndarray,
    config: ModelConfig,
) -> MLPClassifier:
    effective_batch_size = min(MLP_BATCH_SIZE, x_train.shape[0])
    classifier = MLPClassifier(
        hidden_layer_sizes=config.hidden_layers,
        activation="relu",
        solver="adam",
        batch_size=effective_batch_size,
        max_iter=config.max_iter,
        random_state=config.random_seed,
    )
    # Bounded iterations keep local CPU setup fast; full convergence is unnecessary for profiling.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        classifier.fit(x_train, y_train)
    return classifier


def _export_mlp_to_onnx(
    classifier: MLPClassifier,
    n_features: int,
    n_classes: int,
    output_path: Path,
) -> None:
    initializers: list[onnx.TensorProto] = []
    nodes: list[onnx.NodeProto] = []
    current_tensor = INPUT_TENSOR_NAME
    last_layer_idx = len(classifier.coefs_) - 1

    for idx, (weight, bias) in enumerate(
        zip(classifier.coefs_, classifier.intercepts_, strict=True)
    ):
        weight_name = f"layer_{idx}_weight"
        bias_name = f"layer_{idx}_bias"
        matmul_output = f"layer_{idx}_matmul"
        is_last = idx == last_layer_idx
        add_output = OUTPUT_TENSOR_NAME if is_last else f"layer_{idx}_add"

        initializers.append(
            numpy_helper.from_array(weight.astype(np.float32), name=weight_name)
        )
        initializers.append(
            numpy_helper.from_array(bias.astype(np.float32), name=bias_name)
        )
        nodes.append(
            helper.make_node(
                "MatMul",
                inputs=[current_tensor, weight_name],
                outputs=[matmul_output],
                name=f"MatMul_{idx}",
            )
        )
        nodes.append(
            helper.make_node(
                "Add",
                inputs=[matmul_output, bias_name],
                outputs=[add_output],
                name=f"Add_{idx}",
            )
        )

        if is_last:
            current_tensor = add_output
        else:
            relu_output = f"layer_{idx}_relu"
            nodes.append(
                helper.make_node(
                    "Relu",
                    inputs=[add_output],
                    outputs=[relu_output],
                    name=f"Relu_{idx}",
                )
            )
            current_tensor = relu_output

    input_info = helper.make_tensor_value_info(
        INPUT_TENSOR_NAME, TensorProto.FLOAT, [None, n_features]
    )
    output_info = helper.make_tensor_value_info(
        OUTPUT_TENSOR_NAME, TensorProto.FLOAT, [None, n_classes]
    )

    graph = helper.make_graph(
        nodes=nodes,
        name="edge_ai_mlp_fp32",
        inputs=[input_info],
        outputs=[output_info],
        initializer=initializers,
    )
    onnx_model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", ONNX_OPSET_VERSION)],
    )
    onnx_model.ir_version = ONNX_IR_VERSION
    onnx.checker.check_model(onnx_model)
    onnx.save(onnx_model, str(output_path))


def quantize_fp32_to_int8(fp32_path: Path, int8_path: Path) -> Path:
    """Applies dynamic INT8 weight quantization to an FP32 ONNX model.

    Args:
        fp32_path: Path to the source FP32 ONNX model.
        int8_path: Destination path for the quantized INT8 ONNX model.

    Returns:
        Path to the generated INT8 ONNX model.

    Raises:
        FileNotFoundError: If the source FP32 model file does not exist.
    """
    if not fp32_path.exists():
        raise FileNotFoundError(f"FP32 model not found: {fp32_path}")

    # QUInt8 avoids x86 AVX2 saturation warnings on consumer CPUs while delivering 8-bit compression.
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        weight_type=QuantType.QUInt8,
    )
    return int8_path


def build_models_and_dataset(
    models_dir: Path,
    config: ModelConfig | None = None,
    force_rebuild: bool = False,
) -> ModelArtifacts:
    """Creates or loads deterministic FP32/INT8 ONNX models and the fixed test set.

    Args:
        models_dir: Directory where ONNX models and NumPy test arrays are stored.
        config: Model and dataset generation parameters. Uses defaults if None.
        force_rebuild: If True, retrains and overwrites existing model artifacts.

    Returns:
        ModelArtifacts pointing to the FP32 model, INT8 model, and test split files.
    """
    active_config = config or ModelConfig()
    models_dir.mkdir(parents=True, exist_ok=True)

    fp32_path = models_dir / FP32_MODEL_FILENAME
    int8_path = models_dir / INT8_MODEL_FILENAME
    test_features_path = models_dir / TEST_FEATURES_FILENAME
    test_labels_path = models_dir / TEST_LABELS_FILENAME

    artifacts = ModelArtifacts(
        fp32_path=fp32_path,
        int8_path=int8_path,
        test_features_path=test_features_path,
        test_labels_path=test_labels_path,
        input_name=INPUT_TENSOR_NAME,
        output_name=OUTPUT_TENSOR_NAME,
    )

    all_exist = all(
        path.exists()
        for path in (fp32_path, int8_path, test_features_path, test_labels_path)
    )
    if all_exist and not force_rebuild:
        return artifacts

    x_train, x_test, y_train, y_test = _generate_dataset(active_config)
    classifier = _train_mlp(x_train, y_train, active_config)

    _export_mlp_to_onnx(
        classifier=classifier,
        n_features=active_config.n_features,
        n_classes=active_config.n_classes,
        output_path=fp32_path,
    )
    quantize_fp32_to_int8(fp32_path=fp32_path, int8_path=int8_path)

    np.save(test_features_path, x_test)
    np.save(test_labels_path, y_test)
    return artifacts