"""Validated image handling and trained OAI clinical effusion inference."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
import json
import math
from pathlib import Path
from typing import BinaryIO

import numpy as np
import pandas as pd
from PIL import Image
import torch

from xray_model import XrayMultiTaskCNN


REQUIRED_COLUMNS = [
    "patient_id",
    "visit_month",
    "age",
    "bmi",
    "pain_score",
    "effusion_grade",
    "kl_grade",
    "womac_score",
]

RANGES = {
    "visit_month": (0, 240),
    "age": (18, 110),
    "bmi": (10, 70),
    "pain_score": (0, 10),
    "effusion_grade": (0, 3),
    "kl_grade": (0, 4),
    "womac_score": (0, 96),
}

OAI_MODEL_CLINICAL_DATA = (
    Path(__file__).resolve().parent / "data" / "clinical_csv" / "model_clinical.csv"
)
OAI_EFFUSION_MODEL = Path(__file__).resolve().parent / "artifacts" / "oai_effusion_model.json"
OAI_PATIENT_RECORDS = (
    Path(__file__).resolve().parent / "data" / "clinical_csv" / "oai_effusion_training.csv"
)
OAI_XRAY_MODEL = Path(__file__).resolve().parent / "artifacts" / "oai_xray_multitask.pt"
OAI_XRAY_METADATA = Path(__file__).resolve().parent / "artifacts" / "oai_xray_multitask.json"
INTERNAL_PROFILE_ID = "INTERNAL_KOA_REFERENCE"


@dataclass(frozen=True)
class Prediction:
    label: str
    probabilities: dict[str, float]
    risk_score: float
    future_fluid_volume_ml: float | None
    future_effusion_probability: float
    effusion_severity: str
    koa_progression_risk: str
    pain_progression: str
    intervention_need: str
    explanations: list[str]
    visits_used: int
    latest_pain_score: float
    latest_kl_grade: float | None
    latest_effusion_grade: float


def load_xray_model() -> tuple[XrayMultiTaskCNN, dict]:
    """Load the clinically supervised image-only checkpoint for inference."""
    if not OAI_XRAY_MODEL.exists() or not OAI_XRAY_METADATA.exists():
        raise FileNotFoundError("The trained OAI X-ray checkpoint is not available.")
    model = XrayMultiTaskCNN()
    state = torch.load(OAI_XRAY_MODEL, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    metadata = json.loads(OAI_XRAY_METADATA.read_text(encoding="utf-8"))
    return model, metadata


def predict_xray_progression(
    image_source: str | Path | BinaryIO | bytes,
    model: XrayMultiTaskCNN | None = None,
    metadata: dict | None = None,
) -> Prediction:
    """Predict clinically supervised outcomes using only a knee X-ray."""
    if model is None or metadata is None:
        model, metadata = load_xray_model()
    if isinstance(image_source, bytes):
        image_source = BytesIO(image_source)
    image = Image.open(image_source).convert("L").resize((64, 64))
    array = np.asarray(image, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array.copy()).unsqueeze(0).unsqueeze(0)
    tensor = (tensor - 0.5) / 0.25
    with torch.no_grad():
        output = model(tensor)

    calibration = metadata.get("future_probability_calibration", {})
    raw_logit = float(output["future_effusion_logit"].item())
    calibrated_logit = float(calibration.get("scale", 1.0)) * raw_logit + float(
        calibration.get("bias", 0.0)
    )
    future_probability = 1.0 / (1.0 + math.exp(-calibrated_logit))
    current_probability = float(torch.sigmoid(output["current_effusion_logit"])[0])
    kl_grade = int(output["kl_logits"].argmax(1).item())
    pain_score = float((output["pain"].clamp(0, 1) * 10)[0])
    pain_change = float((output["pain_change"].clamp(-1, 1) * 10)[0])

    if future_probability < 0.15:
        severity, risk_level = "Low likelihood", "Low"
    elif future_probability < 0.35:
        severity, risk_level = "Possible", "Moderate"
    else:
        severity, risk_level = "Likely present", "High"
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
    label = "Effusion likely" if future_probability >= 0.35 else "Effusion unlikely"
    return Prediction(
        label=label,
        probabilities={"No effusion": 1.0 - future_probability, "Effusion present": future_probability},
        risk_score=future_probability,
        future_fluid_volume_ml=None,
        future_effusion_probability=future_probability,
        effusion_severity=severity,
        koa_progression_risk=risk_level,
        pain_progression=pain_trajectory,
        intervention_need=pathway,
        explanations=[
            f"estimated radiographic KL grade is {kl_grade}",
            f"estimated current effusion probability is {current_probability:.1%}",
            f"estimated 24-month pain change is {pain_change:+.1f} points",
        ],
        visits_used=1,
        latest_pain_score=pain_score,
        latest_kl_grade=float(kl_grade),
        latest_effusion_grade=current_probability,
    )


def load_clinical_file(file: str | Path | BinaryIO, filename: str | None = None) -> pd.DataFrame:
    """Read CSV or SAS XPORT input and validate the expected clinical schema."""
    inferred_name = filename or getattr(file, "name", str(file))
    suffix = Path(inferred_name).suffix.lower()
    if suffix == ".csv":
        frame = pd.read_csv(file)
    elif suffix == ".xpt":
        frame = pd.read_sas(file, format="xport", encoding="utf-8")
    else:
        raise ValueError("Clinical input must be a .csv or .xpt file.")

    frame.columns = [str(column).strip().lower() for column in frame.columns]
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

    frame = frame[REQUIRED_COLUMNS].copy()
    frame["patient_id"] = frame["patient_id"].astype(str).str.strip()
    if (frame["patient_id"] == "").any():
        raise ValueError("patient_id cannot be empty.")

    for column in REQUIRED_COLUMNS[1:]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
        if frame[column].isna().any():
            raise ValueError(f"Column '{column}' contains missing or non-numeric values.")
        low, high = RANGES[column]
        if not frame[column].between(low, high).all():
            raise ValueError(f"Column '{column}' must be between {low} and {high}.")

    return frame.sort_values(["patient_id", "visit_month"]).reset_index(drop=True)


def load_internal_koa_profile(path: str | Path | None = None) -> pd.DataFrame:
    """Load processed OAI observations and produce one fixed inference profile.

    The median at each visit prevents the UI from selecting an individual record while
    still preserving the longitudinal clinical signal used by the predictor.
    """
    path = Path(path) if path is not None else OAI_MODEL_CLINICAL_DATA
    if not path.exists():
        raise FileNotFoundError(
            "Processed OAI clinical data is required. Expected "
            f"'{path}'. Convert the CPORT archives and map the OAI columns to the "
            "required model schema. Demonstration data is intentionally disabled."
        )
    clinical = pd.read_csv(path)
    clinical.columns = [str(column).strip().lower() for column in clinical.columns]
    required = [column for column in REQUIRED_COLUMNS if column != "kl_grade"]
    missing = [column for column in required if column not in clinical.columns]
    if missing:
        raise ValueError(f"Missing required OAI model columns: {', '.join(missing)}")
    if "kl_grade" not in clinical:
        clinical["kl_grade"] = np.nan
    for column in required[1:]:
        clinical[column] = pd.to_numeric(clinical[column], errors="coerce")
        if clinical[column].isna().any():
            raise ValueError(f"Column '{column}' contains missing or non-numeric values.")
        low, high = RANGES[column]
        if not clinical[column].between(low, high).all():
            raise ValueError(f"Column '{column}' must be between {low} and {high}.")
    clinical["patient_id"] = clinical["patient_id"].astype(str)
    numeric_columns = REQUIRED_COLUMNS[1:]
    profile = clinical.groupby("visit_month", as_index=False)[numeric_columns].median()
    profile.insert(0, "patient_id", INTERNAL_PROFILE_ID)
    return profile[REQUIRED_COLUMNS]


def load_oai_patient_records(path: str | Path = OAI_PATIENT_RECORDS) -> pd.DataFrame:
    """Load predictor-only OAI records used for patient-specific inference."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"OAI patient records not found: {path}")
    columns = [
        "patient_id", "knee_side", "visit_month", "age", "bmi",
        "pain_score", "womac_score", "current_effusion",
        "pain_change", "womac_change",
    ]
    frame = pd.read_csv(path, dtype={"patient_id": str}, usecols=columns)
    frame["patient_id"] = frame["patient_id"].str.strip()
    frame["knee_side"] = frame["knee_side"].str.upper().str.strip()
    if frame.empty or (frame["patient_id"] == "").any():
        raise ValueError("OAI patient records are empty or contain invalid patient IDs.")
    if not frame["knee_side"].isin(["R", "L"]).all():
        raise ValueError("OAI knee_side values must be R or L.")
    for column in columns[2:]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame.sort_values(["patient_id", "knee_side", "visit_month"]).reset_index(drop=True)


def _trained_effusion_probability(patient: pd.DataFrame) -> tuple[float, dict[str, float]]:
    if not OAI_EFFUSION_MODEL.exists():
        raise FileNotFoundError(f"Trained OAI checkpoint not found: {OAI_EFFUSION_MODEL}")
    artifact = json.loads(OAI_EFFUSION_MODEL.read_text(encoding="utf-8"))
    latest = patient.iloc[-1]
    previous = patient.iloc[-2] if len(patient) > 1 else latest
    values = {
        "age": float(latest["age"]),
        "bmi": float(latest["bmi"]),
        "pain_score": float(latest["pain_score"]),
        "womac_score": float(latest["womac_score"]),
        "current_effusion": float(latest["effusion_grade"]),
        "pain_change": float(
            latest["pain_change"]
            if "pain_change" in patient.columns
            else latest["pain_score"] - previous["pain_score"]
        ),
        "womac_change": float(
            latest["womac_change"]
            if "womac_change" in patient.columns
            else latest["womac_score"] - previous["womac_score"]
        ),
    }
    values = {
        name: value if np.isfinite(value) else float(artifact["medians"][name])
        for name, value in values.items()
    }
    standardized = [
        (values[name] - artifact["means"][name]) / artifact["scales"][name]
        for name in artifact["features"]
    ]
    logit = artifact["bias"] + sum(weight * value for weight, value in zip(artifact["weights"], standardized))
    return 1.0 / (1.0 + math.exp(-logit)), artifact


def extract_image_features(image_source: str | Path | BinaryIO | bytes) -> dict[str, float]:
    """Extract normalized appearance features without assuming a specific scanner."""
    if isinstance(image_source, bytes):
        image_source = BytesIO(image_source)
    image = Image.open(image_source).convert("L").resize((256, 256))
    pixels = np.asarray(image, dtype=np.float32) / 255.0

    central = pixels[48:208, 48:208]
    gradient_x = np.abs(np.diff(central, axis=1)).mean()
    gradient_y = np.abs(np.diff(central, axis=0)).mean()
    return {
        "mean_intensity": float(central.mean()),
        "contrast": float(central.std()),
        "edge_density": float((gradient_x + gradient_y) / 2.0),
    }


def _linear_trend(values: np.ndarray, months: np.ndarray) -> float:
    if len(values) < 2 or np.allclose(months, months[0]):
        return 0.0
    return float(np.polyfit(months, values, 1)[0] * 12.0)


def predict_progression(
    image_source: str | Path | BinaryIO | bytes,
    clinical: pd.DataFrame,
    patient_id: str,
) -> Prediction:
    """Fuse image features with temporally ordered clinical observations."""
    patient = clinical.loc[clinical["patient_id"].astype(str) == str(patient_id)].copy()
    if patient.empty:
        raise ValueError(f"No rows found for patient_id '{patient_id}'.")
    patient = patient.sort_values("visit_month")
    latest = patient.iloc[-1]
    months = patient["visit_month"].to_numpy(dtype=float)
    image = extract_image_features(image_source)

    effusion_trend = _linear_trend(patient["effusion_grade"].to_numpy(float), months)
    pain_trend = _linear_trend(patient["pain_score"].to_numpy(float), months)
    womac_trend = _linear_trend(patient["womac_score"].to_numpy(float), months)

    risk, artifact = _trained_effusion_probability(patient)

    threshold = float(artifact["threshold"])
    probabilities = {"No effusion": 1.0 - risk, "Effusion present": risk}
    label = "Effusion likely" if risk >= threshold else "Effusion unlikely"

    # Fluid volume is intentionally unavailable because AllClinical has no
    # segmented or measured fluid-volume target.
    future_fluid_volume_ml = None
    effusion_severity = "Present" if risk >= threshold else "Not detected"

    if risk < 0.33:
        koa_progression_risk = "Low"
    elif risk < 0.66:
        koa_progression_risk = "Moderate"
    else:
        koa_progression_risk = "High"

    if pain_trend > 0.5:
        pain_progression = "Increasing"
    elif pain_trend < -0.5:
        pain_progression = "Decreasing"
    else:
        pain_progression = "Stable"

    intervention_need = (
        "Clinical review recommended"
        if risk >= threshold or koa_progression_risk == "High"
        else "Routine monitoring"
        if koa_progression_risk == "Moderate"
        else "No immediate intervention indicated"
    )

    factors = [
        (latest["effusion_grade"], f"OAI cohort effusion prevalence is {latest['effusion_grade']:.1%}"),
        (max(effusion_trend, 0), f"annualized effusion-grade trend is {effusion_trend:+.2f}"),
        (latest["pain_score"] / 10.0, f"latest pain score is {latest['pain_score']:.1f}/10"),
        (latest["womac_score"] / 96.0, f"latest WOMAC score is {latest['womac_score']:.1f}/96"),
    ]
    explanations = [text for _, text in sorted(factors, reverse=True)[:3]]
    explanations.append("uploaded image validated but excluded from the clinical-only checkpoint")

    return Prediction(
        label=label,
        probabilities=probabilities,
        risk_score=risk,
        future_fluid_volume_ml=future_fluid_volume_ml,
        future_effusion_probability=risk,
        effusion_severity=effusion_severity,
        koa_progression_risk=koa_progression_risk,
        pain_progression=pain_progression,
        intervention_need=intervention_need,
        explanations=explanations,
        visits_used=len(patient),
        latest_pain_score=float(latest["pain_score"]),
        latest_kl_grade=float(latest["kl_grade"]) if pd.notna(latest["kl_grade"]) else None,
        latest_effusion_grade=float(latest["effusion_grade"]),
    )
