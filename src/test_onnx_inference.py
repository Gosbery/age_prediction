"""
test_onnx_inference.py

Run age prediction using the exported ONNX model (age_model.onnx).

Usage:
    python src/test_onnx_inference.py path/to/image.jpg
"""

import sys
import pathlib
from typing import Tuple

import numpy as np
from PIL import Image
import onnxruntime as ort
import tensorflow as tf


# -------------------------------------------------------------------------
# Path configuration
# -------------------------------------------------------------------------

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
ONNX_MODEL_PATH = PROJECT_ROOT / "models" / "age_model.onnx"

# Input size used during training for ResNet50 branch
INPUT_HEIGHT = 128
INPUT_WIDTH = 128
INPUT_CHANNELS = 3


# -------------------------------------------------------------------------
# Preprocessing
# -------------------------------------------------------------------------

def preprocess_image(image_path: pathlib.Path) -> np.ndarray:
    """
    Load an RGB image, resize to (128, 128) and apply the same preprocessing
    as in training (tf.keras.applications.resnet50.preprocess_input).

    Returns
    -------
    np.ndarray
        Preprocessed image of shape (1, 128, 128, 3), dtype float32.
    """
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    img = Image.open(image_path).convert("RGB")
    img = img.resize((INPUT_WIDTH, INPUT_HEIGHT))

    arr = np.asarray(img).astype("float32")
    # Shape: (H, W, 3)
    arr = tf.keras.applications.resnet50.preprocess_input(arr)
    # Add batch dimension: (1, H, W, 3)
    arr = np.expand_dims(arr, axis=0)
    return arr


# -------------------------------------------------------------------------
# Inference
# -------------------------------------------------------------------------

def create_session() -> ort.InferenceSession:
    """
    Create an ONNX Runtime session for the age prediction model.
    """
    if not ONNX_MODEL_PATH.exists():
        raise FileNotFoundError(f"ONNX model not found at: {ONNX_MODEL_PATH}")

    # Use CPU execution provider by default
    sess_options = ort.SessionOptions()
    print(f"[INFO] Loading ONNX model from: {ONNX_MODEL_PATH}")
    session = ort.InferenceSession(
        str(ONNX_MODEL_PATH),
        sess_options,
        providers=["CPUExecutionProvider"],
    )
    print("[INFO] ONNX Runtime session created.")
    return session


def run_inference(
    session: ort.InferenceSession,
    image_tensor: np.ndarray,
) -> Tuple[float, float, float]:
    """
    Run inference on a preprocessed image tensor.

    Parameters
    ----------
    session : ort.InferenceSession
        ONNX Runtime session.
    image_tensor : np.ndarray
        Preprocessed image of shape (1, 128, 128, 3).

    Returns
    -------
    Tuple[float, float, float]
        (age_mu, age_sigma, gender_prob_female)
        where:
            age_mu            = predicted mean age
            age_sigma         = std dev derived from predicted variance
            gender_prob_female = probability of "female" class (index 0)
                                 based on the gender softmax head.
    """
    # Model input name should match the ONNX graph
    input_name = session.get_inputs()[0].name

    outputs = session.run(
        None,
        {input_name: image_tensor},
    )
    # According to export log:
    #   outputs[0] -> age_output, shape (1, 2)
    #   outputs[1] -> gender_output, shape (1, 2)
    age_output = outputs[0]  # (1, 2): [mu, raw_var]
    gender_output = outputs[1]  # (1, 2): softmax logits/probs for 2 classes

    mu = float(age_output[0, 0])
    raw_var = float(age_output[0, 1])

    # Same variance transform as training: var = softplus(raw_var) + 1e-6
    var = float(np.log1p(np.exp(raw_var)) + 1e-6)
    sigma = float(np.sqrt(var))

    # Gender head: assume index 0 = female, index 1 = male (or vice versa
    # depending on the training setup). Here only expose probability of index 0
    # to avoid hard-coding label names.
    gender_probs = gender_output[0]
    gender_prob_female = float(gender_probs[0])

    return mu, sigma, gender_prob_female


# -------------------------------------------------------------------------
# CLI entry point
# -------------------------------------------------------------------------

def main() -> None:
    if len(sys.argv) != 2:
        print("Usage: python src/test_onnx_inference.py path/to/image.jpg")
        sys.exit(1)

    image_path = pathlib.Path(sys.argv[1]).resolve()
    print(f"[INFO] Using image: {image_path}")

    image_tensor = preprocess_image(image_path)
    print(f"[INFO] Preprocessed image shape: {image_tensor.shape}")

    session = create_session()
    age_mu, age_sigma, gender_prob_female = run_inference(session, image_tensor)

    print("----- Prediction -----")
    print(f"Predicted age (mu):      {age_mu:.2f}")
    print(f"Age uncertainty (sigma): {age_sigma:.2f}")
    print(f"Gender prob (index 0):   {gender_prob_female:.4f}")


if __name__ == "__main__":
    main()
