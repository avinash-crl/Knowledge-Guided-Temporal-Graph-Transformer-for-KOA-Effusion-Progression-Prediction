"""Match OAI X-rays to clinical outcomes and train an image-only student model."""

from __future__ import annotations

import argparse
import json
import math
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from graph_transformer_model import XrayGraphTransformer


ROOT = Path(__file__).resolve().parent
CLINICAL_CSV = ROOT / "data" / "clinical_csv" / "oai_effusion_training.csv"
CLINICAL_MODEL = ROOT / "artifacts" / "oai_effusion_model.json"
MANIFEST = ROOT / "data" / "xray_clinical_manifest.csv"
CHECKPOINT = ROOT / "artifacts" / "oai_kg_graph_transformer.pt"
METADATA = ROOT / "artifacts" / "oai_kg_graph_transformer.json"
METRICS = ROOT / "outputs" / "oai_kg_graph_transformer_metrics.json"
IMAGE_PATTERN = re.compile(r"^(\d{7})([LR])$")


def _clinical_teacher_probability(row: pd.Series, artifact: dict) -> float:
    values = []
    for feature in artifact["features"]:
        value = pd.to_numeric(row.get(feature), errors="coerce")
        if not np.isfinite(value):
            value = artifact["medians"][feature]
        values.append((float(value) - artifact["means"][feature]) / artifact["scales"][feature])
    logit = artifact["bias"] + sum(w * value for w, value in zip(artifact["weights"], values))
    return float(1.0 / (1.0 + math.exp(-logit)))


def build_manifest(image_root: Path) -> pd.DataFrame:
    clinical = pd.read_csv(CLINICAL_CSV, dtype={"patient_id": str})
    baseline = clinical.loc[clinical["visit_month"] == 0].copy()
    future_pain = clinical.loc[clinical["visit_month"] == 24, ["patient_id", "knee_side", "pain_score"]]
    future_pain = future_pain.rename(columns={"pain_score": "future_pain_score"})
    baseline = baseline.merge(future_pain, on=["patient_id", "knee_side"], how="left")
    baseline["pain_change_target"] = baseline["future_pain_score"] - baseline["pain_score"]
    baseline = baseline.set_index(["patient_id", "knee_side"], verify_integrity=True)
    clinical_artifact = json.loads(CLINICAL_MODEL.read_text(encoding="utf-8"))

    rows: list[dict] = []
    for split in ("train", "val", "test"):
        for path in sorted((image_root / split).glob("*/*.png")):
            match = IMAGE_PATTERN.fullmatch(path.stem)
            if not match:
                continue
            patient_id, knee_side = match.groups()
            key = (patient_id, knee_side)
            if key not in baseline.index:
                continue
            clinical_row = baseline.loc[key]
            required = ["target_effusion", "current_effusion", "pain_score", "pain_change_target"]
            if any(pd.isna(clinical_row[name]) for name in required):
                continue
            rows.append({
                "image_path": str(path.resolve()),
                "patient_id": patient_id,
                "knee_side": knee_side,
                "split": "validation" if split == "val" else split,
                "kl_grade": int(path.parent.name),
                "future_effusion": int(clinical_row["target_effusion"]),
                "current_effusion": int(clinical_row["current_effusion"]),
                "pain_score": float(clinical_row["pain_score"]),
                "pain_change": float(clinical_row["pain_change_target"]),
                "clinical_teacher_probability": _clinical_teacher_probability(clinical_row, clinical_artifact),
            })
    manifest = pd.DataFrame(rows)
    if manifest.empty:
        raise RuntimeError("No X-rays matched the baseline OAI clinical records.")
    overlap = set(manifest.loc[manifest.split == "train", "patient_id"]) & set(
        manifest.loc[manifest.split != "train", "patient_id"]
    )
    if overlap:
        raise RuntimeError(f"Patient leakage detected across data splits: {len(overlap)} patients")
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(MANIFEST, index=False)
    return manifest


class OaiXrayDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, augment: bool) -> None:
        self.frame = frame.reset_index(drop=True)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, ...]:
        row = self.frame.iloc[index]
        image = Image.open(row.image_path).convert("L").resize((64, 64))
        array = np.asarray(image, dtype=np.float32) / 255.0
        if self.augment:
            if random.random() < 0.5:
                array = np.fliplr(array).copy()
            gain = random.uniform(0.90, 1.10)
            offset = random.uniform(-0.04, 0.04)
            array = np.clip(array * gain + offset, 0, 1)
        tensor = torch.from_numpy(array.copy()).unsqueeze(0)
        tensor = (tensor - 0.5) / 0.25
        return (
            tensor,
            torch.tensor(int(row.kl_grade), dtype=torch.long),
            torch.tensor(float(row.future_effusion), dtype=torch.float32),
            torch.tensor(float(row.current_effusion), dtype=torch.float32),
            torch.tensor(float(row.pain_score) / 10.0, dtype=torch.float32),
            torch.tensor(float(row.pain_change) / 10.0, dtype=torch.float32),
            torch.tensor(float(row.clinical_teacher_probability), dtype=torch.float32),
        )


def _auc(labels: np.ndarray, scores: np.ndarray) -> float:
    positive, negative = labels == 1, labels == 0
    if not positive.any() or not negative.any():
        return float("nan")
    ranks = pd.Series(scores).rank(method="average").to_numpy()
    return float((ranks[positive].sum() - positive.sum() * (positive.sum() + 1) / 2) / (positive.sum() * negative.sum()))


def evaluate(model: nn.Module, loader: DataLoader) -> dict[str, float]:
    model.eval()
    accumulated = {name: [] for name in ("kl", "kl_pred", "future", "future_score", "current", "current_score", "pain", "pain_pred", "change", "change_pred")}
    with torch.no_grad():
        for image, kl, future, current, pain, change, _teacher in loader:
            output = model(image)
            accumulated["kl"].append(kl.numpy())
            accumulated["kl_pred"].append(output["kl_logits"].argmax(1).numpy())
            accumulated["future"].append(future.numpy())
            accumulated["future_score"].append(torch.sigmoid(output["future_effusion_logit"]).numpy())
            accumulated["current"].append(current.numpy())
            accumulated["current_score"].append(torch.sigmoid(output["current_effusion_logit"]).numpy())
            accumulated["pain"].append((pain * 10).numpy())
            accumulated["pain_pred"].append((output["pain"].clamp(0, 1) * 10).numpy())
            accumulated["change"].append((change * 10).numpy())
            accumulated["change_pred"].append((output["pain_change"].clamp(-1, 1) * 10).numpy())
    values = {name: np.concatenate(parts) for name, parts in accumulated.items()}
    return {
        "samples": int(len(values["future"])),
        "future_effusion_auc": _auc(values["future"], values["future_score"]),
        "future_effusion_accuracy_0.5": float(((values["future_score"] >= 0.5) == values["future"]).mean()),
        "current_effusion_auc": _auc(values["current"], values["current_score"]),
        "kl_accuracy": float((values["kl"] == values["kl_pred"]).mean()),
        "pain_mae": float(np.abs(values["pain"] - values["pain_pred"]).mean()),
        "pain_change_mae": float(np.abs(values["change"] - values["change_pred"]).mean()),
    }


def train(image_root: Path, epochs: int, seed: int = 42) -> dict:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(max(1, min(8, torch.get_num_threads())))
    manifest = build_manifest(image_root)
    frames = {name: manifest.loc[manifest.split == name] for name in ("train", "validation", "test")}
    loaders = {
        name: DataLoader(OaiXrayDataset(frame, augment=name == "train"), batch_size=128, shuffle=name == "train", num_workers=0)
        for name, frame in frames.items()
    }
    model = XrayGraphTransformer()
    train_frame = frames["train"]
    future_pos_weight = torch.tensor([(len(train_frame) - train_frame.future_effusion.sum()) / max(train_frame.future_effusion.sum(), 1)])
    current_pos_weight = torch.tensor([(len(train_frame) - train_frame.current_effusion.sum()) / max(train_frame.current_effusion.sum(), 1)])
    class_counts = train_frame.kl_grade.value_counts().reindex(range(5), fill_value=1).to_numpy(float)
    kl_weights = torch.tensor(len(train_frame) / (5 * class_counts), dtype=torch.float32)
    kl_loss = nn.CrossEntropyLoss(weight=kl_weights)
    future_loss = nn.BCEWithLogitsLoss(pos_weight=future_pos_weight)
    current_loss = nn.BCEWithLogitsLoss(pos_weight=current_pos_weight)
    mse = nn.SmoothL1Loss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=2)
    best_auc, best_state, history = -1.0, None, []

    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for image, kl, future, current, pain, change, teacher in loaders["train"]:
            output = model(image)
            hard = future_loss(output["future_effusion_logit"], future)
            soft = nn.functional.binary_cross_entropy_with_logits(output["future_effusion_logit"], teacher)
            loss = (
                1.0 * kl_loss(output["kl_logits"], kl)
                + 1.5 * (0.75 * hard + 0.25 * soft)
                + 0.75 * current_loss(output["current_effusion_logit"], current)
                + 0.5 * mse(output["pain"], pain)
                + 0.35 * mse(output["pain_change"], change)
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        validation = evaluate(model, loaders["validation"])
        scheduler.step(validation["future_effusion_auc"])
        history.append({"epoch": epoch, "loss": float(np.mean(losses)), **validation})
        print(json.dumps(history[-1]), flush=True)
        if validation["future_effusion_auc"] > best_auc:
            best_auc = validation["future_effusion_auc"]
            best_state = {name: value.detach().clone() for name, value in model.state_dict().items()}

    if best_state is None:
        raise RuntimeError("Training did not produce a valid checkpoint.")
    model.load_state_dict(best_state)
    results = {name: evaluate(model, loader) for name, loader in loaders.items()}
    results["matched_samples"] = int(len(manifest))
    results["matched_patients"] = int(manifest.patient_id.nunique())
    results["best_epoch"] = int(max(history, key=lambda row: row["future_effusion_auc"])["epoch"])
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    METRICS.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, CHECKPOINT)
    METADATA.write_text(json.dumps({
        "model_type": "xray_graph_transformer",
        "architecture": "CNN region encoder + spatial graph message passing + Transformer self-attention + multi-task heads",
        "input": "single grayscale knee X-ray, resized to 64x64",
        "training_supervision": "OAI KL grades plus matched clinical effusion and pain outcomes; clinical-teacher distillation",
        "future_horizon_months": 24,
        "image_root": str(image_root.resolve()),
        "risk_thresholds": {"low_below": 0.33, "high_at_or_above": 0.66},
    }, indent=2), encoding="utf-8")
    METRICS.write_text(json.dumps({"results": results, "history": history}, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("image_root", type=Path)
    parser.add_argument("--epochs", type=int, default=8)
    args = parser.parse_args()
    print(json.dumps(train(args.image_root, args.epochs), indent=2))
