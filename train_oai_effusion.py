"""Train an OAI model for future clinical knee-effusion presence."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn


ROOT = Path(__file__).resolve().parent
RAW_DIR = ROOT / "data" / "clinical_csv" / "raw"
TRAINING_CSV = ROOT / "data" / "clinical_csv" / "oai_effusion_training.csv"
PROFILE_CSV = ROOT / "data" / "clinical_csv" / "model_clinical.csv"
MODEL_PATH = ROOT / "artifacts" / "oai_effusion_model.json"
METRICS_PATH = ROOT / "outputs" / "oai_effusion_metrics.json"

FEATURES = [
    "age",
    "bmi",
    "pain_score",
    "womac_score",
    "current_effusion",
    "pain_change",
    "womac_change",
]


def _presence(frame: pd.DataFrame, visit: str, side: str) -> pd.Series:
    bulge = pd.to_numeric(frame[f"V{visit}{side}KEFFB"], errors="coerce")
    tap = pd.to_numeric(frame[f"V{visit}{side}KEFFPT"], errors="coerce")
    known = bulge.notna() | tap.isin([0, 1])
    result = ((bulge == 1) | (tap == 1)).astype(float)
    return result.where(known)


def _visit_frame(visit: str) -> pd.DataFrame:
    path = RAW_DIR / f"allclinical{visit}.csv"
    columns = pd.read_csv(path, nrows=0).columns
    bmi = "P01BMI" if visit == "00" else f"V{visit}BMI"
    required = [
        "ID", f"V{visit}AGE", bmi,
        f"V{visit}WOMKPR", f"V{visit}WOMKPL",
        f"V{visit}WOMTSR", f"V{visit}WOMTSL",
        f"V{visit}RKEFFB", f"V{visit}LKEFFB",
        f"V{visit}RKEFFPT", f"V{visit}LKEFFPT",
    ]
    missing = [column for column in required if column not in columns]
    if missing:
        raise ValueError(f"{path.name} is missing: {', '.join(missing)}")
    return pd.read_csv(path, usecols=required, low_memory=False)


def build_training_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    visits = {code: _visit_frame(code) for code in ("00", "03", "06")}
    months = {"00": 0, "03": 24, "06": 48}
    records: list[pd.DataFrame] = []
    profiles: list[pd.DataFrame] = []

    for code, frame in visits.items():
        bmi_column = "P01BMI" if code == "00" else f"V{code}BMI"
        for side in ("R", "L"):
            profiles.append(pd.DataFrame({
                "patient_id": frame["ID"].astype(str),
                "visit_month": months[code],
                "knee_side": side,
                "age": pd.to_numeric(frame[f"V{code}AGE"], errors="coerce"),
                "bmi": pd.to_numeric(frame[bmi_column], errors="coerce"),
                "pain_score": pd.to_numeric(frame[f"V{code}WOMKP{side}"], errors="coerce") / 2.0,
                "womac_score": pd.to_numeric(frame[f"V{code}WOMTS{side}"], errors="coerce"),
                "effusion_grade": _presence(frame, code, side),
            }))

    profile = pd.concat(profiles, ignore_index=True)
    for current_month, future_month in ((0, 24), (24, 48)):
        current = profile.loc[profile["visit_month"] == current_month].copy()
        future = profile.loc[profile["visit_month"] == future_month, ["patient_id", "knee_side", "effusion_grade"]]
        future = future.rename(columns={"effusion_grade": "target_effusion"})
        sample = current.merge(future, on=["patient_id", "knee_side"], how="inner")
        if current_month == 0:
            sample["pain_change"] = 0.0
            sample["womac_change"] = 0.0
        else:
            prior = profile.loc[profile["visit_month"] == 0, ["patient_id", "knee_side", "pain_score", "womac_score"]]
            prior = prior.rename(columns={"pain_score": "prior_pain", "womac_score": "prior_womac"})
            sample = sample.merge(prior, on=["patient_id", "knee_side"], how="left")
            sample["pain_change"] = sample["pain_score"] - sample["prior_pain"]
            sample["womac_change"] = sample["womac_score"] - sample["prior_womac"]
        sample = sample.rename(columns={"effusion_grade": "current_effusion"})
        sample["target_month"] = future_month
        records.append(sample[["patient_id", "knee_side", "visit_month", "target_month", *FEATURES, "target_effusion"]])

    training = pd.concat(records, ignore_index=True).dropna(subset=["target_effusion"])
    training["target_effusion"] = training["target_effusion"].astype(int)
    return training, profile


def _auc(y: np.ndarray, scores: np.ndarray) -> float:
    positive = y == 1
    negative = y == 0
    if not positive.any() or not negative.any():
        return float("nan")
    ranks = pd.Series(scores).rank(method="average").to_numpy()
    return float((ranks[positive].sum() - positive.sum() * (positive.sum() + 1) / 2) / (positive.sum() * negative.sum()))


def _metrics(y: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, float]:
    predicted = scores >= threshold
    tp = int(((predicted == 1) & (y == 1)).sum())
    tn = int(((predicted == 0) & (y == 0)).sum())
    fp = int(((predicted == 1) & (y == 0)).sum())
    fn = int(((predicted == 0) & (y == 1)).sum())
    return {
        "auc": _auc(y, scores),
        "accuracy": float((tp + tn) / len(y)),
        "sensitivity": float(tp / max(tp + fn, 1)),
        "specificity": float(tn / max(tn + fp, 1)),
        "prevalence": float(y.mean()),
        "n": int(len(y)),
    }


def train(seed: int = 42) -> dict[str, object]:
    np.random.seed(seed)
    torch.manual_seed(seed)
    training, profile = build_training_data()
    ids = np.array(sorted(training["patient_id"].unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    train_ids, validation_ids = set(ids[: int(.70 * len(ids))]), set(ids[int(.70 * len(ids)): int(.85 * len(ids))])
    split = np.where(training["patient_id"].isin(train_ids), "train", np.where(training["patient_id"].isin(validation_ids), "validation", "test"))
    training["split"] = split

    train_frame = training.loc[training["split"] == "train"]
    medians = train_frame[FEATURES].median()
    means = train_frame[FEATURES].fillna(medians).mean()
    scales = train_frame[FEATURES].fillna(medians).std().replace(0, 1)

    def arrays(frame: pd.DataFrame) -> tuple[torch.Tensor, torch.Tensor]:
        x = ((frame[FEATURES].fillna(medians) - means) / scales).to_numpy(np.float32)
        y = frame["target_effusion"].to_numpy(np.float32).reshape(-1, 1)
        return torch.from_numpy(x), torch.from_numpy(y)

    x_train, y_train = arrays(train_frame)
    x_validation, y_validation = arrays(training.loc[training["split"] == "validation"])
    model = nn.Linear(len(FEATURES), 1)
    positives = float(y_train.sum())
    loss_function = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([(len(y_train) - positives) / max(positives, 1)]))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.03, weight_decay=0.001)
    best_loss, best_state = float("inf"), None
    for _ in range(600):
        optimizer.zero_grad()
        loss = loss_function(model(x_train), y_train)
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            validation_loss = float(loss_function(model(x_validation), y_validation))
        if validation_loss < best_loss:
            best_loss = validation_loss
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    model.load_state_dict(best_state)

    with torch.no_grad():
        validation_scores = torch.sigmoid(model(x_validation)).numpy().ravel()
    validation_y = y_validation.numpy().ravel()
    thresholds = np.linspace(0.05, 0.95, 181)
    threshold = float(max(thresholds, key=lambda value: _metrics(validation_y, validation_scores, value)["sensitivity"] + _metrics(validation_y, validation_scores, value)["specificity"]))

    artifact = {
        "model_type": "logistic_regression",
        "target": "future clinical effusion presence at 24-month horizon",
        "features": FEATURES,
        "medians": medians.to_dict(),
        "means": means.to_dict(),
        "scales": scales.to_dict(),
        "weights": model.weight.detach().numpy().ravel().tolist(),
        "bias": float(model.bias.detach().item()),
        "threshold": threshold,
        "seed": seed,
    }
    metrics = {}
    for name in ("train", "validation", "test"):
        frame = training.loc[training["split"] == name]
        x, y = arrays(frame)
        with torch.no_grad():
            scores = torch.sigmoid(model(x)).numpy().ravel()
        metrics[name] = _metrics(y.numpy().ravel(), scores, threshold)
    metrics["patients"] = int(training["patient_id"].nunique())
    metrics["samples"] = int(len(training))

    TRAINING_CSV.parent.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    training.to_csv(TRAINING_CSV, index=False)
    # Aggregate OAI observations only; no fabricated KL grade is introduced.
    profile.groupby("visit_month", as_index=False).agg({
        "age": "median", "bmi": "median", "pain_score": "median",
        "effusion_grade": "mean", "womac_score": "median",
    }).assign(patient_id="OAI_COHORT", kl_grade=np.nan).to_csv(PROFILE_CSV, index=False)
    MODEL_PATH.write_text(json.dumps(artifact, indent=2), encoding="utf-8")
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


if __name__ == "__main__":
    print(json.dumps(train(), indent=2))
