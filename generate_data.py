"""Create 500 synthetic wheat field records using NumPy seed 42."""

from pathlib import Path
import numpy as np
import pandas as pd

DATASET_PATH = Path(__file__).resolve().parent / "data" / "wheat_fields.csv"
SEED = 42
RECORD_COUNT = 500
STAGE_BASELINES = {
    "Sowing": 105,
    "Crown Root Initiation": 145,
    "Tillering": 115,
    "Jointing": 65,
    "Grain Filling": 15,
}
FEATURES = ["soil_nitrogen", "organic_carbon", "field_area", "crop_stage"]
TARGET = "urea_applied"
UNITS = {
    "soil_nitrogen": "kg/ha",
    "organic_carbon": "%",
    "field_area": "ha",
    "crop_stage": "categorical",
    "urea_applied": "kg/ha",
}


def generate_dataset(path=DATASET_PATH):
    """Write the reproducible data and return the resulting DataFrame."""
    rng = np.random.default_rng(SEED)
    nitrogen = rng.uniform(150, 600, RECORD_COUNT).round(1)
    carbon = rng.uniform(0.2, 1.2, RECORD_COUNT).round(2)
    area = rng.uniform(0.5, 5.0, RECORD_COUNT).round(2)

    repeats = RECORD_COUNT // len(STAGE_BASELINES) 
    stages = np.repeat(list(STAGE_BASELINES), repeats)
    baselines = np.repeat(list(STAGE_BASELINES.values()), repeats)

    nitrogen_deficiency = (600 - nitrogen) / 450
    carbon_deficiency = (1.2 - carbon) / 1.0
    demand_factor = (
        0.35 + 0.35 * nitrogen_deficiency
        + 0.15 * carbon_deficiency + 0.20 * nitrogen_deficiency ** 2
    )
    
    # Area determines the field total downstream. The target is a per-hectare rate.
    noise = rng.normal(0, 3, RECORD_COUNT)
    rates = np.maximum(baselines * demand_factor + noise, 0).round(2)
    dataset = pd.DataFrame(dict(zip(
        FEATURES + [TARGET], [nitrogen, carbon, area, stages, rates]
    )))
    dataset = dataset.iloc[rng.permutation(RECORD_COUNT)].reset_index(drop=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_csv(path, index=False)
    return dataset


if __name__ == "__main__":
    print(f"Saved {len(generate_dataset())} records to {DATASET_PATH}")
