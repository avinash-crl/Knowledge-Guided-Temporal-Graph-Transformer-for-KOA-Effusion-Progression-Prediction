from io import BytesIO
import unittest

import numpy as np
from PIL import Image, ImageDraw

from alignment_estimation import estimate_knee_alignment


def synthetic_knee(femur_shift: int = 0, tibia_shift: int = 0) -> bytes:
    image = Image.fromarray(np.full((256, 256), 20, dtype=np.uint8))
    draw = ImageDraw.Draw(image)
    draw.line((128, 8, 128 + femur_shift, 92), fill=230, width=28)
    draw.ellipse((82, 84, 174, 145), fill=205)
    draw.line((128, 164, 128 + tibia_shift, 250), fill=230, width=28)
    stream = BytesIO()
    image.save(stream, format="PNG")
    return stream.getvalue()


class AlignmentEstimationTests(unittest.TestCase):
    def test_straight_synthetic_knee(self):
        result = estimate_knee_alignment(synthetic_knee())
        self.assertLess(result["alignment_deviation_degrees"], 3.0)
        self.assertEqual(result["alignment_category"], "Near-straight alignment")
        self.assertFalse(result["clinical_measurement"])

    def test_angled_synthetic_knee_changes_result(self):
        straight = estimate_knee_alignment(synthetic_knee())
        angled = estimate_knee_alignment(synthetic_knee(femur_shift=-18, tibia_shift=18))
        self.assertGreater(angled["alignment_deviation_degrees"], straight["alignment_deviation_degrees"])


if __name__ == "__main__":
    unittest.main()
