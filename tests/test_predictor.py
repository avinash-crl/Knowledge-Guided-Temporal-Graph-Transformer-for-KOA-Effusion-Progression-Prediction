from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

from predictor import INTERNAL_PROFILE_ID, load_clinical_file, load_internal_koa_profile, predict_progression


CSV = """patient_id,visit_month,age,bmi,pain_score,effusion_grade,kl_grade,womac_score
P1,0,60,28,3,1,2,25
P1,12,61,29,7,3,3,58
"""


def image_bytes() -> BytesIO:
    gradient = np.tile(np.arange(256, dtype=np.uint8), (256, 1))
    buffer = BytesIO()
    Image.fromarray(gradient).save(buffer, format="PNG")
    buffer.seek(0)
    return buffer


class PredictorTests(unittest.TestCase):
    def test_csv_and_image_are_fused(self):
        clinical = load_clinical_file(StringIO(CSV), "visits.csv")
        result = predict_progression(image_bytes(), clinical, "P1")
        self.assertIn(result.label, {"Effusion likely", "Effusion unlikely"})
        self.assertAlmostEqual(sum(result.probabilities.values()), 1.0, places=6)
        self.assertEqual(result.visits_used, 2)
        self.assertEqual(len(result.explanations), 4)
        self.assertIsNone(result.future_fluid_volume_ml)
        self.assertGreaterEqual(result.future_effusion_probability, 0.0)
        self.assertLessEqual(result.future_effusion_probability, 1.0)
        self.assertIn(result.effusion_severity, {"Present", "Not detected"})
        self.assertIn(result.koa_progression_risk, {"Low", "Moderate", "High"})
        self.assertIn(result.pain_progression, {"Increasing", "Stable", "Decreasing"})
        self.assertEqual(result.latest_pain_score, 7.0)
        self.assertEqual(result.latest_kl_grade, 3.0)
        self.assertEqual(result.latest_effusion_grade, 3.0)
        self.assertIn(
            result.intervention_need,
            {
                "Clinical review recommended",
                "Routine monitoring",
                "No immediate intervention indicated",
            },
        )

    def test_missing_column_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Missing required columns"):
            load_clinical_file(StringIO("patient_id,age\nP1,60\n"), "bad.csv")

    def test_out_of_range_value_is_rejected(self):
        bad = CSV.replace("P1,12,61,29,7,3,3,58", "P1,12,61,29,17,3,3,58")
        with self.assertRaisesRegex(ValueError, "pain_score"):
            load_clinical_file(StringIO(bad), "bad.csv")

    def test_internal_profile_is_aggregated_without_patient_choice(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model_clinical.csv"
            path.write_text(CSV, encoding="utf-8")
            profile = load_internal_koa_profile(path)
            self.assertEqual(profile["patient_id"].unique().tolist(), [INTERNAL_PROFILE_ID])
            self.assertEqual(profile["visit_month"].tolist(), [0.0, 12.0])
            self.assertTrue((profile[["effusion_grade", "kl_grade"]] % 1 == 0).all().all())
            result = predict_progression(image_bytes(), profile, INTERNAL_PROFILE_ID)
            self.assertEqual(result.visits_used, 2)

    def test_demo_fallback_is_disabled(self):
        with TemporaryDirectory() as directory:
            missing = Path(directory) / "model_clinical.csv"
            with self.assertRaisesRegex(FileNotFoundError, "Demonstration data is intentionally disabled"):
                load_internal_koa_profile(missing)


if __name__ == "__main__":
    unittest.main()
