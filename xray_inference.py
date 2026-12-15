"""Standalone inference API for the clinically supervised OAI X-ray model."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
import json
import math
from pathlib import Path
from typing import BinaryIO

import numpy as np
from PIL import Image
import torch

from graph_transformer_model import XrayGraphTransformer
from improved_xray_model import ImprovedXrayGraphTransformer, prepare_xray_image


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "artifacts" / "oai_kg_graph_transformer.pt"
METADATA_PATH = ROOT / "artifacts" / "oai_kg_graph_transformer.json"
ENSEMBLE_DIR = ROOT / "artifacts" / "oai_xray_ensemble"


@dataclass(frozen=True)
class XrayPrediction:
    future_effusion_probability: float
    effusion_severity: float | None
    risk_level: str
    pain_trajectory: str
    suggested_pathway: str
    estimated_pain_score: float
    estimated_kl_grade: int
    current_effusion_probability: float
    estimated_pain_change: float
    current_effusion_uncertainty: float = 0.0
    future_effusion_uncertainty: float = 0.0
    ensemble_agreement: str = "Unavailable"
    current_fluid_volume_ml: float | None = None
    future_fluid_volume_ml: float | None = None


def load_trained_xray_checkpoint() -> tuple[object, dict]:
    if not MODEL_PATH.exists() or not METADATA_PATH.exists():
        raise FileNotFoundError("The trained OAI X-ray checkpoint is missing.")
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    if metadata.get("model_type") == "pretrained_resnet18_graph_transformer_ensemble":
        backbone_path = ENSEMBLE_DIR / "backbone.pt"
        fold_paths = sorted(ENSEMBLE_DIR.glob("fold_*.pt"))
        if not backbone_path.exists() or not fold_paths:
            raise FileNotFoundError("The improved X-ray ensemble files are incomplete.")
        backbone_state = torch.load(backbone_path, map_location="cpu", weights_only=True)
        ensemble = []
        for fold_path in fold_paths:
            payload = torch.load(fold_path, map_location="cpu", weights_only=True)
            model = ImprovedXrayGraphTransformer(pretrained=False)
            model.backbone.load_state_dict(backbone_state)
            model.load_state_dict(payload["head_state"], strict=False)
            model.eval()
            ensemble.append((model, payload))
        return ensemble, metadata

    model = XrayGraphTransformer()
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu", weights_only=True))
    model.eval()
    return model, metadata


def predict_from_xray(
    image_source: str | Path | BinaryIO | bytes,
    model: object,
    metadata: dict,
) -> XrayPrediction:
    if isinstance(image_source, bytes):
        image_source = BytesIO(image_source)
    if metadata.get("model_type") == "pretrained_resnet18_graph_transformer_ensemble":
        tensor = prepare_xray_image(image_source).unsqueeze(0)
        future_values, current_values, pain_values, change_values, kl_values = [], [], [], [], []
        with torch.inference_mode():
            for member, payload in model:
                output = member(tensor)
                future_scale, future_bias = payload["future_calibration"]
                current_scale, current_bias = payload["current_calibration"]
                future_values.append(float(torch.sigmoid(output["future_effusion_logit"] * future_scale + future_bias)[0]))
                current_values.append(float(torch.sigmoid(output["current_effusion_logit"] * current_scale + current_bias)[0]))
                pain_values.append(float((output["pain"].clamp(0, 1) * 10)[0]))
                change_values.append(float((output["pain_change"].clamp(-1, 1) * 10)[0]))
                kl_values.append(torch.softmax(output["kl_logits"], 1)[0].numpy())
        future_probability = float(np.mean(future_values))
        current_probability = float(np.mean(current_values))
        future_uncertainty = float(np.std(future_values))
        current_uncertainty = float(np.std(current_values))
        pain_score, pain_change = float(np.mean(pain_values)), float(np.mean(change_values))
        kl_grade = int(np.mean(kl_values, axis=0).argmax())
        max_uncertainty = max(future_uncertainty, current_uncertainty)
        agreement = "High" if max_uncertainty < 0.05 else "Moderate" if max_uncertainty < 0.10 else "Low"
    else:
        image = Image.open(image_source).convert("L").resize((64, 64))
        pixels = np.asarray(image, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(pixels.copy()).unsqueeze(0).unsqueeze(0)
        tensor = (tensor - 0.5) / 0.25
        with torch.no_grad():
            output = model(tensor)
        calibration = metadata.get("future_probability_calibration", {})
        raw_logit = float(output["future_effusion_logit"].item())
        logit = float(calibration.get("scale", 1.0)) * raw_logit + float(calibration.get("bias", 0.0))
        future_probability = 1.0 / (1.0 + math.exp(-logit))
        current_probability = float(torch.sigmoid(output["current_effusion_logit"])[0])
        pain_score = float((output["pain"].clamp(0, 1) * 10)[0])
        pain_change = float((output["pain_change"].clamp(-1, 1) * 10)[0])
        kl_grade = int(output["kl_logits"].argmax(1).item())
        future_uncertainty = current_uncertainty = 0.0
        agreement = "Unavailable"

    risk_thresholds = metadata.get("risk_thresholds", {})
    low_below = float(risk_thresholds.get("low_below", 0.35))
    high_at_or_above = float(risk_thresholds.get("high_at_or_above", 0.65))
    if future_probability < low_below:
        risk_level = "Low"
    elif future_probability < high_at_or_above:
        risk_level = "Moderate"
    else:
        risk_level = "High"
    if pain_change > 0.5:
        pain_trajectory = "Increasing"
    elif pain_change < -0.5:
        pain_trajectory = "Decreasing"
    else:
        pain_trajectory = "Stable"
    pathway = (
        "Clinical review recommended"
        if risk_level == "High" or current_probability >= 0.5
        else "Routine monitoring"
        if risk_level == "Moderate"
        else "Conservative monitoring"
    )
    return XrayPrediction(
        future_effusion_probability=future_probability,
        # Presence probabilities cannot establish fluid amount or severity grade.
        effusion_severity=None,
        risk_level=risk_level,
        pain_trajectory=pain_trajectory,
        suggested_pathway=pathway,
        estimated_pain_score=pain_score,
        estimated_kl_grade=kl_grade,
        current_effusion_probability=current_probability,
        estimated_pain_change=pain_change,
        current_effusion_uncertainty=current_uncertainty,
        future_effusion_uncertainty=future_uncertainty,
        ensemble_agreement=agreement,
    )
