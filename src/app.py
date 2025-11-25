"""
app.py

Flask service for running age prediction using the ONNX model on CPU.
"""

import pathlib

import numpy as np
from PIL import Image
import onnxruntime as ort
import tensorflow as tf
from flask import Flask, jsonify, request

# -------------------------------------------------------------------------
# Path configuration
# -------------------------------------------------------------------------

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
ONNX_MODEL_PATH = PROJECT_ROOT / "models" / "age_model.onnx"

INPUT_HEIGHT = 128
INPUT_WIDTH = 128
INPUT_CHANNELS = 3

app = Flask(__name__)


# -------------------------------------------------------------------------
# ONNX Runtime session and inference helpers
# -------------------------------------------------------------------------

def create_session() -> ort.InferenceSession:
    """
    Create an ONNX Runtime session for the age prediction model.
    """
    if not ONNX_MODEL_PATH.exists():
        raise FileNotFoundError(f"ONNX model not found at: {ONNX_MODEL_PATH}")

    sess_options = ort.SessionOptions()
    app.logger.info(f"Loading ONNX model from: {ONNX_MODEL_PATH}")
    session = ort.InferenceSession(
        str(ONNX_MODEL_PATH),
        sess_options,
        providers=["CPUExecutionProvider"],
    )
    app.logger.info("ONNX Runtime session created.")
    return session


# 初始化时创建全局 session，避免每次请求重复创建
onnx_session = create_session()


def preprocess_pil_image(img: Image.Image) -> np.ndarray:
    """
    Convert a PIL.Image to a preprocessed tensor suitable for ONNX model.

    Returns:
        np.ndarray of shape (1, 128, 128, 3), dtype float32.
    """
    img = img.convert("RGB")
    img = img.resize((INPUT_WIDTH, INPUT_HEIGHT))

    arr = np.asarray(img).astype("float32")
    arr = tf.keras.applications.resnet50.preprocess_input(arr)
    arr = np.expand_dims(arr, axis=0)
    return arr


def run_inference(image_tensor: np.ndarray) -> dict:
    """
    Run ONNX inference on a preprocessed image tensor.

    Returns:
        dict with age mean, rounded age, uncertainty and gender prob.
    """
    input_name = onnx_session.get_inputs()[0].name

    outputs = onnx_session.run(
        None,
        {input_name: image_tensor},
    )

    age_output = outputs[0]      # (1, 2): [mu, raw_var]
    gender_output = outputs[1]   # (1, 2): probs for 2 classes

    mu = float(age_output[0, 0])
    raw_var = float(age_output[0, 1])

    # var = softplus(raw_var) + 1e-6
    var = float(np.log1p(np.exp(raw_var)) + 1e-6)
    sigma = float(np.sqrt(var))

    gender_probs = gender_output[0]
    gender_prob_index0 = float(gender_probs[0])

    return {
        "age": mu,
        "age_rounded": int(round(mu)),
        "age_sigma": sigma,
        "gender_prob_index0": gender_prob_index0,
    }


# -------------------------------------------------------------------------
# Flask routes
# -------------------------------------------------------------------------

@app.get("/health")
def health_check():
    """
    Basic liveness check.
    """
    return jsonify({"status": "ok"})


@app.post("/predict")
def predict():
    """
    Receive an uploaded image file and run age prediction.
    """
    if "file" not in request.files:
        return jsonify({"error": "missing file field"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "empty filename"}), 400

    try:
        img = Image.open(file.stream)
    except Exception as exc:
        app.logger.exception("Failed to open image.")
        return jsonify({"error": f"invalid image: {exc}"}), 400

    try:
        image_tensor = preprocess_pil_image(img)
        result = run_inference(image_tensor)
    except Exception as exc:
        app.logger.exception("Inference failed.")
        return jsonify({"error": f"inference error: {exc}"}), 500

    return jsonify(result)


if __name__ == "__main__":
    # Development server
    app.run(host="0.0.0.0", port=5000, debug=True)
