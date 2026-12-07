"""Flask REST API serving the Craigslist price-segment XGBoost model (Lab 13)."""
import json
import os
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, request
from flask_cors import CORS

from features import RAW_INPUTS, engineer

BASE = Path(__file__).resolve().parent
MODEL_PATH = Path(os.getenv("MODEL_PATH", BASE / "model" / "model.joblib"))
METRICS_PATH = Path(os.getenv("METRICS_PATH", BASE / "model" / "metrics.json"))

app = Flask(__name__)
CORS(app, origins=os.getenv("CORS_ORIGINS", "http://localhost:4200").split(","))

_bundle = joblib.load(MODEL_PATH)
PIPE, CLASSES = _bundle["pipeline"], _bundle["classes"]


@app.route("/")
def home():
    return jsonify({"message": "Vehicle Price Segment API", "endpoints": ["/api/health", "/api/metrics", "/api/predict"]})


@app.route("/api/health")
def health():
    return jsonify({"status": "ok", "model": "XGBoost", "classes": CLASSES})


@app.route("/api/metrics")
def metrics():
    m = json.loads(METRICS_PATH.read_text())
    keep = {k: m[k] for k in ("data", "reported", "xgb_cv_accuracy", "selected_features") if k in m}
    keep["models"] = {k: {"test": v["test"], "overfit_gap": v["overfit_gap"]} for k, v in m["models"].items()}
    keep["xgb_importance"] = m.get("xgb_importance", [])[:10]
    return jsonify(keep)


@app.route("/api/predict", methods=["POST"])
def predict():
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return jsonify({"error": "Send a JSON object with vehicle fields."}), 400
    try:
        year = int(body.get("year"))
        odometer = float(body.get("odometer"))
    except (TypeError, ValueError):
        return jsonify({"error": "'year' and 'odometer' are required numbers."}), 400
    if not 1900 <= year <= 2022 or odometer < 0:
        return jsonify({"error": "year must be 1900-2022 and odometer >= 0."}), 400
    row = {k: body.get(k) for k in RAW_INPUTS}
    row.update(year=year, odometer=odometer)
    proba = PIPE.predict_proba(engineer(pd.DataFrame([row])))[0]
    best = int(proba.argmax())
    return jsonify({"segment": CLASSES[best], "confidence": round(float(proba[best]), 4),
                    "probabilities": {c: round(float(p), 4) for c, p in zip(CLASSES, proba)}})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=os.getenv("FLASK_DEBUG") == "1")
