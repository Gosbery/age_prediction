"""
export_to_onnx.py

Convert the trained Keras ResNet50 age model (resnet50.h5)
to ONNX format (age_model.onnx) for deployment.
"""

import pathlib
from typing import Tuple

import tensorflow as tf
from tensorflow.keras.models import load_model
import tf2onnx
import onnx


# -------------------------------------------------------------------------
# Path configuration
# -------------------------------------------------------------------------

# Project root: .../age_prediction
PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]

# Trained Keras model (.h5)
KERAS_MODEL_PATH = PROJECT_ROOT / "models" / "resnet50.h5"

# Exported ONNX model path
ONNX_MODEL_PATH = PROJECT_ROOT / "models" / "age_model.onnx"

# Input size for the ResNet50 age model
# This follows the training setup: img_size=(128, 128), 3 channels (RGB)
INPUT_HEIGHT = 128
INPUT_WIDTH = 128
INPUT_CHANNELS = 3


# -------------------------------------------------------------------------
# Model loading
# -------------------------------------------------------------------------

def load_keras_model() -> tf.keras.Model:
    """
    Load the trained Keras ResNet50 model from disk.

    The model was originally compiled with custom loss/metrics
    but ONNX export only requires the architecture and weights,
    so compile=False is sufficient here.
    """
    if not KERAS_MODEL_PATH.exists():
        raise FileNotFoundError(f"Keras model not found at: {KERAS_MODEL_PATH}")

    print(f"[INFO] Loading Keras model from: {KERAS_MODEL_PATH}")
    model = load_model(
        KERAS_MODEL_PATH,
        compile=False,
    )
    print("[INFO] Keras model loaded.")
    return model


# -------------------------------------------------------------------------
# ONNX export
# -------------------------------------------------------------------------

def export_to_onnx(model: tf.keras.Model) -> pathlib.Path:
    """
    Export the given Keras model to ONNX format.

    Returns
    -------
    pathlib.Path
        Path to the exported ONNX file.
    """
    # Dynamic batch dimension is represented by None
    input_signature = (
        tf.TensorSpec(
            shape=(None, INPUT_HEIGHT, INPUT_WIDTH, INPUT_CHANNELS),
            dtype=tf.float32,
            name="input",
        ),
    )

    print(f"[INFO] Exporting model to ONNX: {ONNX_MODEL_PATH}")
    ONNX_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Perform the conversion; opset 13 is a reasonable default
    tf2onnx.convert.from_keras(
        model,
        input_signature=input_signature,
        opset=13,
        output_path=str(ONNX_MODEL_PATH),
    )

    print("[INFO] ONNX export completed.")

    return ONNX_MODEL_PATH


def inspect_onnx_model(onnx_path: pathlib.Path) -> None:
    """
    Print basic information about the exported ONNX model:
    input/output names and shapes.
    """
    print(f"[INFO] Loading ONNX model from: {onnx_path}")
    model_onnx = onnx.load(str(onnx_path))

    print("[INFO] ONNX model inputs:")
    for input_tensor in model_onnx.graph.input:
        shape = [
            dim.dim_value if dim.dim_value != 0 else "?"
            for dim in input_tensor.type.tensor_type.shape.dim
        ]
        print(f"  - {input_tensor.name}: shape={shape}")

    print("[INFO] ONNX model outputs:")
    for output_tensor in model_onnx.graph.output:
        shape = [
            dim.dim_value if dim.dim_value != 0 else "?"
            for dim in output_tensor.type.tensor_type.shape.dim
        ]
        print(f"  - {output_tensor.name}: shape={shape}")


# -------------------------------------------------------------------------
# Entry point
# -------------------------------------------------------------------------

def main() -> None:
    print(f"[INFO] Project root: {PROJECT_ROOT}")
    print(f"[INFO] Keras model path: {KERAS_MODEL_PATH}")
    print(f"[INFO] Target ONNX path: {ONNX_MODEL_PATH}")

    model = load_keras_model()
    onnx_path = export_to_onnx(model)
    inspect_onnx_model(onnx_path)


if __name__ == "__main__":
    main()
