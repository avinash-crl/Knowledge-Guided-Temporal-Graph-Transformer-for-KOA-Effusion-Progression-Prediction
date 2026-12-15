"""Simulation must remain reproducible, clearly labelled, and isolated."""
import csv
from io import BytesIO
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from streamlit.testing.v1 import AppTest

from simulated_volume import (
    file_hash,
    illustrative_volume_from_probability,
    load_simulation_model,
    predict_simulated_volume,
)
from train_simulated_volume import synthetic_targets
from xray_inference import load_trained_xray_checkpoint

ROOT = Path(__file__).resolve().parents[1]


class SimulationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, _ = load_trained_xray_checkpoint()
        cls.artifact = load_simulation_model()
        with (ROOT / "data/xray_clinical_manifest.csv").open(newline="", encoding="utf-8") as stream:
            cls.rows = list(csv.DictReader(stream))
        cls.first = Path(cls.rows[0]["image_path"]).read_bytes()
        cls.last = Path(cls.rows[-1]["image_path"]).read_bytes()

    def test_synthetic_targets_and_protected_sources(self):
        targets = synthetic_targets(self.rows[:20])
        np.testing.assert_array_equal(targets, synthetic_targets(self.rows[:20]))
        self.assertTrue(np.isfinite(targets).all())
        self.assertTrue(((targets >= 0) & (targets <= 40)).all())
        audit = json.loads((ROOT / "outputs/simulation/training_audit.json").read_text())
        for name, digest in audit["protected_input_sha256"].items():
            self.assertEqual(file_hash(ROOT / name), digest, name)
        with (ROOT / "data/simulation/SYNTHETIC_volume_training.csv").open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 6093)
        self.assertTrue(all(r["label_source"] == "SYNTHETIC_FORMULA_NOT_MEASURED" for r in rows))

    def test_image_dependency_and_repeatability(self):
        one = predict_simulated_volume(self.first, self.model, self.artifact)
        again = predict_simulated_volume(self.first, self.model, self.artifact)
        two = predict_simulated_volume(self.last, self.model, self.artifact)
        self.assertEqual(one, again)
        self.assertNotEqual(one, two)
        self.assertTrue(one["simulation_only"])
        self.assertIn("not measured", one["disclaimer"])

    def test_probability_display_calibration_ranges(self):
        self.assertLess(illustrative_volume_from_probability(0.19), 0.5)
        self.assertGreaterEqual(illustrative_volume_from_probability(0.20), 0.5)
        self.assertLessEqual(illustrative_volume_from_probability(0.64), 4.0)
        self.assertGreaterEqual(illustrative_volume_from_probability(0.65), 5.0)
        self.assertLessEqual(illustrative_volume_from_probability(0.84), 10.0)
        self.assertGreaterEqual(illustrative_volume_from_probability(0.85), 10.0)

    def test_ui_excludes_simulated_volume_and_resets_on_image_change(self):
        upload = BytesIO(self.first)
        upload.name = "sample.png"
        with patch("streamlit.file_uploader", return_value=upload), patch("streamlit.download_button", return_value=False) as download:
            app = AppTest.from_file(str(ROOT / "app.py")).run(timeout=60)
            self.assertEqual(len(app.toggle), 0)
            next(b for b in app.button if b.label == "Run OA analysis").click().run(timeout=60)
            self.assertEqual(len(app.exception), 0)
            self.assertEqual(len(app.error), 0)
            metrics = {m.label: m.value for m in app.metric}
            self.assertIn("Current KL grade", metrics)
            self.assertNotIn("Current fluid level (mL)", metrics)
            self.assertNotIn("Future fluid level (mL · 24 months)", metrics)
            report = json.loads(download.call_args.kwargs["data"])
            self.assertNotIn("synthetic_volume_demo", report)
            self.assertNotIn("fluid", json.dumps(report).lower())
            self.assertEqual(download.call_args.kwargs["file_name"], "kneegraph_oa_assessment.json")
        replacement = BytesIO(self.last)
        replacement.name = "different.png"
        with patch("streamlit.file_uploader", return_value=replacement):
            app.run(timeout=60)
            self.assertEqual(len(app.exception), 0)
            self.assertNotIn("Current KL grade", {m.label for m in app.metric})
            next(b for b in app.button if b.label == "Run OA analysis").click().run(timeout=60)
            self.assertIn("Current KL grade", {m.label for m in app.metric})
        with patch("streamlit.file_uploader", return_value=None):
            app.run(timeout=60)
            self.assertEqual(len(app.exception), 0)
            self.assertNotIn("Current KL grade", {m.label for m in app.metric})


if __name__ == "__main__":
    unittest.main()
