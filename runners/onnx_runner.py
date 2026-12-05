"""CPU-only ONNX Runtime inference runner for benchmarking."""

from pathlib import Path

import numpy as np
import onnxruntime as ort

CPU_EXECUTION_PROVIDER = "CPUExecutionProvider"
BINARY_CLASSIFICATION_THRESHOLD = 0.0


class OnnxCpuRunner:
    """Executes deterministic CPU inference on an ONNX model."""

    def __init__(
        self,
        model_path: Path,
        input_name: str | None = None,
        output_name: str | None = None,
        intra_op_num_threads: int | None = None,
    ) -> None:
        """Initializes an ONNX Runtime CPU session for the given model.

        Args:
            model_path: Path to the `.onnx` model file.
            input_name: Optional override for the model input tensor name.
            output_name: Optional override for the model output tensor name.
            intra_op_num_threads: Optional CPU thread cap for intra-op parallelism.

        Raises:
            FileNotFoundError: If `model_path` does not exist.
            ValueError: If `intra_op_num_threads` is provided and not positive.
        """
        if not model_path.exists():
            raise FileNotFoundError(f"ONNX model not found: {model_path}")
        if intra_op_num_threads is not None and intra_op_num_threads <= 0:
            raise ValueError("intra_op_num_threads must be a positive integer.")

        self.model_path = model_path
        session_options = ort.SessionOptions()
        session_options.graph_optimization_level = (
            ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        )
        if intra_op_num_threads is not None:
            session_options.intra_op_num_threads = intra_op_num_threads

        self._session = ort.InferenceSession(
            str(model_path),
            sess_options=session_options,
            providers=[CPU_EXECUTION_PROVIDER],
        )
        self.input_name = input_name or self._session.get_inputs()[0].name
        self.output_name = output_name or self._session.get_outputs()[0].name

    def predict_batch(self, batch: np.ndarray) -> np.ndarray:
        """Runs a single forward pass on a feature batch.

        Args:
            batch: 2D array of input features.

        Returns:
            Raw model output array (logits or scores).

        Raises:
            ValueError: If the batch is empty.
        """
        if batch.size == 0:
            raise ValueError("Input batch cannot be empty.")

        # Contiguous float32 buffers avoid silent per-call copies inside ONNX Runtime.
        contiguous_batch = np.ascontiguousarray(batch, dtype=np.float32)
        outputs = self._session.run(
            [self.output_name],
            {self.input_name: contiguous_batch},
        )
        return np.asarray(outputs[0])

    def predict_dataset(self, features: np.ndarray, batch_size: int = 64) -> np.ndarray:
        """Runs batched inference across an entire dataset.

        Args:
            features: Array of test samples whose first axis is sample count.
            batch_size: Number of samples processed per forward pass.

        Returns:
            Concatenated raw model outputs for all samples.

        Raises:
            ValueError: If `features` is empty or `batch_size` is not positive.
        """
        if features.shape[0] == 0:
            raise ValueError("Dataset features cannot be empty.")
        if batch_size <= 0:
            raise ValueError("batch_size must be a positive integer.")

        contiguous_features = np.ascontiguousarray(features, dtype=np.float32)
        chunks = [
            self.predict_batch(contiguous_features[start : start + batch_size])
            for start in range(0, contiguous_features.shape[0], batch_size)
        ]
        return np.concatenate(chunks, axis=0)

    def predict_classes(self, features: np.ndarray, batch_size: int = 64) -> np.ndarray:
        """Predicts discrete class indices across a dataset.

        Args:
            features: Array of test samples.
            batch_size: Number of samples processed per forward pass.

        Returns:
            1D integer array of predicted class labels.
        """
        raw_outputs = self.predict_dataset(features=features, batch_size=batch_size)
        if raw_outputs.ndim == 1:
            return (raw_outputs >= BINARY_CLASSIFICATION_THRESHOLD).astype(np.int64)
        if raw_outputs.shape[1] == 1:
            return (
                raw_outputs.reshape(-1) >= BINARY_CLASSIFICATION_THRESHOLD
            ).astype(np.int64)
        return np.argmax(raw_outputs, axis=1).astype(np.int64)