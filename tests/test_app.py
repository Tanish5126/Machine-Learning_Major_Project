"""Check the saved artifacts, dose rules and ten rendered Streamlit results."""

import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd
from sklearn.model_selection import train_test_split
from streamlit.testing.v1 import AppTest

from generate_data import DATASET_PATH, FEATURES, SEED, STAGE_BASELINES, TARGET, generate_dataset
from utils import estimate_dose, load_artifacts

ROOT = Path(__file__).resolve().parents[1]


class DoseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.metadata = load_artifacts()
        cls.limit = cls.metadata["safe_upper_limit_kg_ha"]

    def test_dataset_and_metadata(self):
        fields = pd.read_csv(DATASET_PATH)
        self.assertEqual(fields.shape, (500, 5))
        self.assertEqual(fields.columns.tolist(), FEATURES + [TARGET])
        self.assertEqual(fields["crop_stage"].value_counts().to_dict(), dict.fromkeys(STAGE_BASELINES, 100))
        self.assertFalse(fields.isna().any().any())
        self.assertTrue((fields[TARGET] >= 0).all())
        with tempfile.TemporaryDirectory() as directory:
            regenerated = Path(directory) / "fields.csv"
            generate_dataset(regenerated)
            self.assertEqual(regenerated.read_bytes(), DATASET_PATH.read_bytes())
        training, testing = train_test_split(fields, test_size=0.2, random_state=SEED)
        self.assertEqual(self.metadata["dataset_seed"], SEED)
        self.assertEqual(self.metadata["training_records"], len(training))
        self.assertEqual(self.metadata["testing_records"], len(testing))
        for feature, bounds in self.metadata["training_ranges"].items():
            self.assertEqual(bounds, {"min": training[feature].min(), "max": training[feature].max()})
        scores = self.metadata["test_rmse_kg_ha"]
        linear, polynomial = scores["Linear Regression"], scores["Degree 2 Polynomial Regression"]
        self.assertTrue(all(math.isfinite(score) for score in scores.values()))
        winner = "Linear Regression" if linear <= polynomial + 1e-6 else "Degree 2 Polynomial Regression"
        self.assertEqual(self.metadata["selected_model"], winner)

    def test_dose_limits_and_validation(self):
        inputs = dict(soil_nitrogen=300, organic_carbon=0.6, field_area=2.3, crop_stage="Tillering")
        model = Mock()
        for raw, rate, capped in [(-5, 0, False), (130, 130, False), (131, 130, True)]:
            with self.subTest(raw=raw):
                model.predict.return_value = [raw]
                result = estimate_dose(model, self.metadata, inputs)
                self.assertEqual(result["recommended_rate"], rate)
                self.assertEqual(result["upper_limit_exceeded"], capped)
                self.assertEqual(result["negative_prediction"], raw < 0)
                self.assertAlmostEqual(result["total_urea"], rate * 2.3)
                self.assertAlmostEqual(result["maximum_field_dose"], 130 * 2.3)
        for area in [0, -1, float("nan"), float("inf"), 11]:
            with self.subTest(area=area), self.assertRaises(ValueError):
                estimate_dose(model, self.metadata, dict(inputs, field_area=area))
        result = estimate_dose(model, self.metadata, dict(inputs, field_area=10))
        self.assertEqual(result["out_of_range_features"], ["field_area"])

    def test_app_start_and_missing_artifacts(self):
        app = AppTest.from_file(str(ROOT / "app.py")).run()
        self.assertFalse(app.exception)
        self.assertFalse(app.metric)
        self.assertTrue(any("local soil testing" in note.value for note in app.info))
        self.assertEqual((app.slider[0].value, app.slider[1].value), (250, 0.60))
        self.assertEqual(app.selectbox[0].value, "Crown Root Initiation")
        with patch("utils.load_artifacts", side_effect=FileNotFoundError):
            app = AppTest.from_file(str(ROOT / "app.py")).run()
            self.assertFalse(app.exception)
            self.assertIn("model_selection.ipynb", app.error[0].value)

    def test_ten_rendered_doses(self):
        ranges = self.metadata["training_ranges"]
        nitrogen_min = ranges["soil_nitrogen"]["min"]
        carbon_min = ranges["organic_carbon"]["min"]
        carbon_max = ranges["organic_carbon"]["max"]
        cri = "Crown Root Initiation"
        scenarios = [
            ("Normal Sowing", 300, 0.60, 2.0, "Sowing"),
            ("Normal Crown Root Initiation", 300, 0.60, 2.0, cri),
            ("Normal Tillering", 300, 0.60, 2.0, "Tillering"),
            ("Normal Jointing", 300, 0.60, 2.0, "Jointing"),
            ("Normal Grain Filling", 300, 0.60, 2.0, "Grain Filling"),
            ("Low nitrogen and carbon above the dose limit", 100, 0.10, 2.0, cri),
            ("Nitrogen below the training minimum", math.ceil(nitrogen_min) - 1, 0.65, 2.0, "Jointing"),
            ("Carbon above the training maximum", 300, round(carbon_max + 0.10, 2), 2.0, "Tillering"),
            ("Soil inputs at or near training boundaries", math.ceil(nitrogen_min), carbon_min, 2.0, "Sowing"),
            ("Same conditions as TC02 with larger area", 300, 0.60, 4.0, cri),
        ]
        rows = []
        for number, (scenario, nitrogen, carbon, area, stage) in enumerate(scenarios, 1):
            inputs = dict(zip(FEATURES, [nitrogen, carbon, area, stage]))
            raw = float(self.model.predict(pd.DataFrame([inputs], columns=FEATURES))[0])
            expected_rate = sorted([0.0, raw, self.limit])[1]
            expected_total = expected_rate * area
            expected_cap_warning = raw > self.limit
            expected_range_warnings = [
                feature for feature, bounds in ranges.items()
                if inputs[feature] < bounds["min"] or inputs[feature] > bounds["max"]
            ]

            app = AppTest.from_file(str(ROOT / "app.py")).run()
            app.slider[0].set_value(nitrogen)
            app.slider[1].set_value(carbon)
            app.number_input[0].set_value(area)
            app.selectbox[0].set_value(stage)
            app.button[0].click().run()
            outputs = [float(metric.value.split()[0]) for metric in app.metric]
            actual_raw, actual_rate, actual_total = outputs if len(outputs) == 3 else [math.nan] * 3
            warnings = [warning.value for warning in app.warning]
            actual_cap_warning = any("exceeds the demonstration upper limit" in warning for warning in warnings)
            range_labels = {
                "soil_nitrogen": "Available Soil Nitrogen",
                "organic_carbon": "Soil Organic Carbon",
                "field_area": "Field Area",
            }
            actual_range_warnings = [
                feature for feature, label in range_labels.items()
                if any(warning.startswith(label) and "outside its training range" in warning
                       for warning in warnings)
            ]
            passed = (
                not app.exception and not app.error
                and math.isclose(raw, actual_raw, abs_tol=0.02)
                and math.isclose(expected_rate, actual_rate, abs_tol=0.02)
                and math.isclose(expected_total, actual_total, abs_tol=0.02)
                and expected_cap_warning == actual_cap_warning
                and expected_range_warnings == actual_range_warnings
                and (raw < 0) == any("invalid negative quantity" in warning for warning in warnings)
            )
            rows.append({
                "test_id": f"TC{number:02}", "scenario": scenario, **inputs,
                "expected_raw_rate_kg_ha": raw, "app_raw_rate_kg_ha": actual_raw,
                "expected_rate_kg_ha": expected_rate, "app_rate_kg_ha": actual_rate,
                "expected_total_kg": expected_total, "app_total_kg": actual_total,
                "expected_upper_limit_warning": expected_cap_warning,
                "actual_upper_limit_warning": actual_cap_warning,
                "expected_range_warning": ", ".join(expected_range_warnings),
                "actual_range_warning": ", ".join(actual_range_warnings),
                "status": "PASS" if passed else "FAIL",
            })
        pd.DataFrame(rows).to_csv(ROOT / "tests" / "test_table.csv", index=False, float_format="%.2f")
        self.assertTrue(rows[5]["actual_upper_limit_warning"], "TC06 must demonstrate real capping")
        self.assertEqual([row["test_id"] for row in rows if row["status"] != "PASS"], [])
