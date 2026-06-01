"""
api/app.py
Flask REST API for Hospital Readmission Prediction.

Endpoints
---------
GET  /health          → liveness check
POST /predict         → single patient prediction
POST /predict/batch   → batch prediction (list of patients)
"""

import os
import sys

# Allow imports from src/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import joblib
import pandas as pd
from flask import Flask, request, jsonify

from features import engineer_features


# ── App setup ────────────────────────────────────────────────────────────────

app = Flask(__name__)

MODEL_PATH   = os.path.join(os.path.dirname(__file__), "..", "models", "xgb_model.pkl")
FEATURE_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "feature_names.pkl")

try:
    model         = joblib.load(MODEL_PATH)
    feature_names = joblib.load(FEATURE_PATH)
    print(f"[api] Model loaded — {len(feature_names)} features")
except FileNotFoundError:
    model         = None
    feature_names = []
    print("[api] WARNING: No trained model found. Run src/train.py first.")


# ── Helpers ───────────────────────────────────────────────────────────────────

def _risk_band(prob: float) -> str:
    if prob >= 0.65:
        return "high"
    if prob >= 0.40:
        return "medium"
    return "low"


def _make_prediction(record: dict) -> dict:
    """Turn a raw patient dict into a prediction dict."""
    df = pd.DataFrame([record])

    # Re-align columns to match training order; unknown features default to 0
    df = df.reindex(columns=feature_names, fill_value=0)

    prob     = float(model.predict_proba(df)[0][1])
    readmit  = prob >= 0.5

    return {
        "readmission_probability": round(prob, 4),
        "readmit_predicted":       readmit,
        "risk_band":               _risk_band(prob),
    }


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status":        "ok",
        "model_loaded":  model is not None,
        "n_features":    len(feature_names),
    })


@app.route("/predict", methods=["POST"])
def predict():
    """
    Predict 30-day readmission for a single patient.

    Body (JSON)
    -----------
    {
        "age":                   7,
        "num_lab_procedures":   42,
        "num_medications":      15,
        "number_diagnoses":      7,
        "time_in_hospital":      5,
        "insulin":               1,
        ...
    }

    Response
    --------
    {
        "readmission_probability": 0.6123,
        "readmit_predicted":       true,
        "risk_band":               "high"
    }
    """
    if model is None:
        return jsonify({"error": "Model not loaded. Run training first."}), 503

    data = request.get_json(silent=True)
    if not data or not isinstance(data, dict):
        return jsonify({"error": "Request body must be a JSON object."}), 400

    try:
        result = _make_prediction(data)
        return jsonify(result)
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/predict/batch", methods=["POST"])
def predict_batch():
    """
    Predict 30-day readmission for a list of patients.

    Body (JSON) — array of patient objects:
    [
        {"age": 7, "num_lab_procedures": 42, ...},
        {"age": 5, "num_lab_procedures": 30, ...}
    ]

    Response:
    {
        "predictions": [
            {"readmission_probability": 0.61, "readmit_predicted": true,  "risk_band": "high"},
            {"readmission_probability": 0.28, "readmit_predicted": false, "risk_band": "low"}
        ],
        "count": 2
    }
    """
    if model is None:
        return jsonify({"error": "Model not loaded. Run training first."}), 503

    data = request.get_json(silent=True)
    if not data or not isinstance(data, list):
        return jsonify({"error": "Request body must be a JSON array."}), 400

    try:
        predictions = [_make_prediction(record) for record in data]
        return jsonify({"predictions": predictions, "count": len(predictions)})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "true").lower() == "true"
    print(f"[api] Starting Flask on http://localhost:{port}")
    app.run(host="0.0.0.0", port=port, debug=debug)
