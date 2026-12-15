"""Keep presence probabilities distinct from untrained measurements."""
from io import BytesIO
from pathlib import Path
import unittest
from unittest.mock import patch

from PIL import Image
from streamlit.testing.v1 import AppTest

from xray_inference import load_trained_xray_checkpoint, predict_from_xray


class OutputContractTests(unittest.TestCase):
    def test_inference_and_result_cards(self):
        upload = BytesIO()
        Image.new("L", (224, 224), 128).save(upload, format="PNG")
        upload.name = "test.png"
        upload.seek(0)
        model, metadata = load_trained_xray_checkpoint()
        result = predict_from_xray(upload.getvalue(), model, metadata)
        self.assertIsNone(result.effusion_severity)
        self.assertIsNone(result.current_fluid_volume_ml)
        self.assertIsNone(result.future_fluid_volume_ml)
        self.assertTrue(0 <= result.future_effusion_probability <= 1)
        self.assertTrue(0 <= result.current_effusion_probability <= 1)

        with patch("streamlit.file_uploader", return_value=upload):
            app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"))
            app.run(timeout=60)
            self.assertEqual(len(app.exception), 0)
            run = next(button for button in app.button if button.label == "Run OA analysis")
            run.click().run(timeout=60)
            self.assertEqual(len(app.exception), 0)
            metrics = {metric.label: metric.value for metric in app.metric}
            self.assertIn("Current KL grade", metrics)
            self.assertIn("Current OA severity", metrics)
            self.assertTrue(metrics["24-month progression proxy"].endswith("%"))
            self.assertNotIn("Current fluid level (mL)", metrics)
            self.assertFalse(any("<small>Resolution</small>" in element.value for element in app.markdown))
        with patch("streamlit.file_uploader", return_value=None):
            app.run(timeout=60)
            self.assertEqual(len(app.exception), 0)
            self.assertNotIn("Current KL grade", {m.label for m in app.metric})


if __name__ == "__main__":
    unittest.main()
