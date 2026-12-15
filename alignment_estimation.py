"""Non-diagnostic knee alignment screening from a cropped AP/PA X-ray."""
from __future__ import annotations

from io import BytesIO
import math

import numpy as np
from PIL import Image


def _shaft_angle(pixels: np.ndarray, start: float, stop: float) -> tuple[float, int]:
    """Estimate a bright-bone centreline angle from vertical using row centroids."""
    height, width = pixels.shape
    y0, y1 = int(height * start), int(height * stop)
    x0, x1 = int(width * 0.12), int(width * 0.88)
    roi = pixels[y0:y1, x0:x1]
    threshold = float(np.percentile(roi, 72))
    ys, xs, weights = [], [], []
    for local_y, row in enumerate(roi):
        mask = row >= threshold
        if int(mask.sum()) < max(4, int(roi.shape[1] * 0.04)):
            continue
        row_weights = np.maximum(row[mask] - threshold, 0.01)
        coordinates = np.flatnonzero(mask).astype(np.float64) + x0
        ys.append(float(local_y + y0))
        xs.append(float(np.average(coordinates, weights=row_weights)))
        weights.append(float(row_weights.sum()))
    if len(ys) < 8:
        raise ValueError("The bone shafts are not sufficiently visible for alignment screening.")
    y = np.asarray(ys)
    x = np.asarray(xs)
    w = np.asarray(weights)
    # Down-weight unusually bright rows and use a weighted least-squares centreline.
    w = np.minimum(w, np.percentile(w, 85))
    design = np.column_stack([y, np.ones_like(y)])
    slope = np.linalg.lstsq(design * np.sqrt(w[:, None]), x * np.sqrt(w), rcond=None)[0][0]
    return math.degrees(math.atan(float(slope))), len(ys)


def estimate_knee_alignment(image_bytes: bytes) -> dict[str, float | str]:
    """Return an image-plane femur–tibia alignment deviation estimate.

    This measures centrelines inside the cropped radiograph. It is not a clinical
    hip-knee-ankle angle and cannot diagnose varus, valgus, rotation, or deformity.
    """
    image = Image.open(BytesIO(image_bytes)).convert("L").resize((256, 256))
    pixels = np.asarray(image, dtype=np.float64) / 255.0
    if float(pixels.std()) < 0.035:
        raise ValueError("Image contrast is too low for alignment screening.")
    femur, femur_rows = _shaft_angle(pixels, 0.05, 0.36)
    tibia, tibia_rows = _shaft_angle(pixels, 0.64, 0.95)
    signed = tibia - femur
    deviation = abs(signed)
    if deviation < 3.0:
        category = "Near-straight alignment"
    elif deviation < 7.0:
        category = "Mild angular deviation"
    else:
        category = "Marked angular deviation"
    direction = "rightward" if signed > 0.5 else "leftward" if signed < -0.5 else "neutral"
    support = min(femur_rows, tibia_rows) / max(1, int(256 * 0.31))
    confidence = "High" if support >= 0.75 else "Moderate" if support >= 0.45 else "Low"
    return {
        "alignment_deviation_degrees": round(deviation, 1),
        "signed_image_plane_deviation_degrees": round(signed, 1),
        "alignment_category": category,
        "image_direction": direction,
        "technical_confidence": confidence,
        "method": "bright-bone row centrelines in upper femoral and lower tibial shaft regions",
        "clinical_measurement": False,
    }
