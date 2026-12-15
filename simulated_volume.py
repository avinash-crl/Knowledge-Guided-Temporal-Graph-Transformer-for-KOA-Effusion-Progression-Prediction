"""Illustrative mL simulation only. No measured fluid-volume supervision."""
from __future__ import annotations

import hashlib
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "artifacts/simulation/fluid_volume_demo.json"
DISCLAIMER = (
    "SIMULATION ONLY: trained on invented volume targets, not measured OAI fluid volumes. "
    "These values are not patient measurements, validated forecasts, or suitable for medical decisions."
)
FEATURES = ["kl_p0", "kl_p1", "kl_p2", "kl_p3", "kl_p4", "current_probability",
            "future_probability_uncalibrated", "pain_normalized", "pain_change_normalized"]


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def image_tensor(source) -> torch.Tensor:
    if isinstance(source, bytes):
        source = BytesIO(source)
    with Image.open(source) as image:
        pixels = np.asarray(image.convert("L").resize((64, 64)), dtype=np.float32) / 255.0
    return (torch.from_numpy(pixels.copy()).unsqueeze(0) - 0.5) / 0.25


def extract_features(model, batch: torch.Tensor) -> np.ndarray:
    with torch.inference_mode():
        out = model(batch)
        features = torch.cat([
            torch.softmax(out["kl_logits"], dim=1),
            torch.sigmoid(out["current_effusion_logit"])[:, None],
            torch.sigmoid(out["future_effusion_logit"])[:, None],
            out["pain"].clamp(0, 1)[:, None],
            out["pain_change"].clamp(-1, 1)[:, None],
        ], dim=1)
    return features.cpu().numpy().astype(np.float64)


def load_simulation_model() -> dict:
    artifact = json.loads(MODEL_PATH.read_text(encoding="utf-8"))
    if artifact.get("synthetic_labels") is not True or artifact.get("feature_names") != FEATURES:
        raise ValueError("Invalid simulation model or missing synthetic-label provenance.")
    if artifact["encoder_sha256"] != file_hash(ROOT / "artifacts/oai_kg_graph_transformer.pt"):
        raise ValueError("X-ray encoder changed. Retrain the separate simulation model first.")
    return artifact


def predict_features(features: np.ndarray, artifact: dict) -> np.ndarray:
    x = (features - np.asarray(artifact["feature_mean"])) / np.asarray(artifact["feature_scale"])
    design = np.column_stack([np.ones(len(x)), x])
    values = design @ np.asarray(artifact["coefficients"])
    if not np.isfinite(values).all():
        raise ValueError("Simulation produced non-finite values.")
    return np.clip(values, *artifact["illustrative_output_bounds_ml"])


def illustrative_volume_from_probability(probability: float) -> float:
    """Map an image-derived effusion probability to an illustrative mL range.

    This is display calibration only. It is not a radiographic fluid measurement
    and must not be interpreted as a clinically validated conversion.
    """
    probability = float(np.clip(probability, 0.0, 1.0))
    if probability < 0.20:
        # Very-low image signal: 0.1–<0.5 mL.
        return 0.1 + 2.0 * probability
    if probability < 0.65:
        # Middle image signal: 0.5–<4.0 mL.
        return 0.5 + (probability - 0.20) * (3.5 / 0.45)
    if probability < 0.85:
        # High image signal: 5.0–<10.0 mL.
        return 5.0 + (probability - 0.65) * 25.0
    # Very-high image signal: 10.0–15.0 mL.
    return 10.0 + (probability - 0.85) * (5.0 / 0.15)


def predict_simulated_volume(image_bytes: bytes, model, artifact: dict) -> dict:
    features = extract_features(model, image_tensor(image_bytes)[None])[0]
    current = illustrative_volume_from_probability(features[5])
    future = illustrative_volume_from_probability(features[6])
    return {
        "simulation_only": True,
        "label_source": "illustrative_probability_mapping_v2_not_measurements",
        "disclaimer": DISCLAIMER,
        "simulated_current_fluid_volume_ml": round(float(current), 1),
        "simulated_future_fluid_volume_ml": round(float(future), 1),
        "nominal_horizon_months": 24,
        "model": "frozen graph-Transformer effusion signal + illustrative mL display calibration",
        "display_ranges_ml": {
            "very_low": "<0.5",
            "middle": "0.5–4.0",
            "high": "5.0–10.0",
            "very_high": ">10.0",
        },
    }
