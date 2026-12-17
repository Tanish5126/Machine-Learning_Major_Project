"""Load the fitted pipeline and prepare a bounded field dose."""

import json
import math
from pathlib import Path

import joblib
import pandas as pd

MODEL_DIR = Path(__file__).resolve().parent / "models"
SAFE_UPPER_LIMIT = 130.0
INPUT_BOUNDS = {
    "soil_nitrogen": (0, 800),
    "organic_carbon": (0.0, 2.0),
    "field_area": (0.1, 10.0),
}


def load_artifacts(model_dir=MODEL_DIR):
    """Read metadata and load the locally trained pipeline."""
    metadata = json.loads((model_dir / "model_metadata.json").read_text(encoding="utf-8"))
    return joblib.load(model_dir / "urea_model.joblib"), metadata


def estimate_dose(model, metadata, inputs):
    """Validate inputs, predict a rate and return the dose and warning flags."""
    for feature, (low, high) in INPUT_BOUNDS.items():
        value = inputs[feature]
        if not math.isfinite(value) or not low <= value <= high:
            raise ValueError(f"{feature} must be between {low} and {high}.")
    if inputs["crop_stage"] not in metadata["crop_stages"]:
        raise ValueError("Select a supported crop stage.")

    row = pd.DataFrame([inputs], columns=metadata["features"])
    raw = float(model.predict(row)[0])
    if not math.isfinite(raw):
        raise ValueError("The model returned a non-finite estimate.")
    limit = metadata["safe_upper_limit_kg_ha"]
    rate = min(max(raw, 0.0), limit)
    area = inputs["field_area"]
    outside = [
        feature for feature, bounds in metadata["training_ranges"].items()
        if not bounds["min"] <= inputs[feature] <= bounds["max"]
    ]
    return {
        "raw_prediction": raw,
        "recommended_rate": rate,
        "total_urea": rate * area,
        "maximum_field_dose": limit * area,
        "upper_limit_exceeded": raw > limit,
        "negative_prediction": raw < 0,
        "out_of_range_features": outside,
    }
