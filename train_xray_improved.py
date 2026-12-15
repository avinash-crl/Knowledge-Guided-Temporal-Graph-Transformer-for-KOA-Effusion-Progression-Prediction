"""Train a patient-grouped five-fold ensemble for X-ray effusion risk."""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from improved_xray_model import ImprovedXrayGraphTransformer, prepare_xray_image
from train_xray_multitask import build_manifest


ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "artifacts" / "improved_xray_tokens.pt"
ENSEMBLE_DIR = ROOT / "artifacts" / "oai_xray_ensemble"
METADATA = ROOT / "artifacts" / "oai_kg_graph_transformer.json"
METRICS = ROOT / "outputs" / "oai_kg_graph_transformer_metrics.json"


class ImagePairDataset(Dataset):
    def __init__(self, frame: pd.DataFrame) -> None:
        self.frame = frame.reset_index(drop=True)

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        path = self.frame.iloc[index].image_path
        return prepare_xray_image(path), prepare_xray_image(path, augment=True, seed=10_000 + index)


class TokenDataset(Dataset):
    def __init__(self, tokens: torch.Tensor, augmented: torch.Tensor, frame: pd.DataFrame, train: bool) -> None:
        self.tokens, self.augmented = tokens, augmented
        self.frame = frame.reset_index(drop=True)
        self.train = train

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, ...]:
        row = self.frame.iloc[index]
        token = self.augmented[index] if self.train and random.random() < 0.5 else self.tokens[index]
        if self.train:
            token = token.float() + torch.randn_like(token.float()) * 0.008
        return (
            token.float(),
            torch.tensor(int(row.kl_grade), dtype=torch.long),
            torch.tensor(float(row.future_effusion), dtype=torch.float32),
            torch.tensor(float(row.current_effusion), dtype=torch.float32),
            torch.tensor(float(row.pain_score) / 10.0, dtype=torch.float32),
            torch.tensor(float(row.pain_change) / 10.0, dtype=torch.float32),
            torch.tensor(float(row.clinical_teacher_probability), dtype=torch.float32),
        )


def grouped_folds(frame: pd.DataFrame, folds: int, seed: int) -> np.ndarray:
    """Assign whole patients to approximately outcome-stratified folds."""
    patients = frame.groupby("patient_id", as_index=False).agg(
        future=("future_effusion", "max"), current=("current_effusion", "max"), kl=("kl_grade", "max")
    )
    patients["stratum"] = patients.future.astype(str) + patients.current.astype(str) + patients.kl.clip(0, 4).astype(str)
    rng = np.random.default_rng(seed)
    patient_fold: dict[str, int] = {}
    for _, group in patients.groupby("stratum"):
        ids = group.patient_id.astype(str).to_numpy()
        rng.shuffle(ids)
        for offset, patient_id in enumerate(ids):
            patient_fold[patient_id] = offset % folds
    return frame.patient_id.astype(str).map(patient_fold).to_numpy(int)


def extract_tokens(frame: pd.DataFrame, batch_size: int, force: bool) -> tuple[torch.Tensor, torch.Tensor]:
    if CACHE.exists() and not force:
        payload = torch.load(CACHE, map_location="cpu", weights_only=True)
        if payload.get("paths") == frame.image_path.tolist():
            print("Using cached 224px pretrained image tokens", flush=True)
            return payload["tokens"], payload["augmented"]

    encoder = ImprovedXrayGraphTransformer(pretrained=True)
    encoder.freeze_backbone()
    loader = DataLoader(ImagePairDataset(frame), batch_size=batch_size, shuffle=False, num_workers=0)
    original_parts, augmented_parts = [], []
    with torch.inference_mode():
        for batch_index, (original, augmented) in enumerate(loader, 1):
            joined = torch.cat((original, augmented), dim=0)
            encoded = encoder.encode(joined)
            original_encoded, augmented_encoded = encoded.chunk(2)
            original_parts.append(original_encoded.half().cpu())
            augmented_parts.append(augmented_encoded.half().cpu())
            if batch_index % 10 == 0 or batch_index == len(loader):
                print(f"Feature extraction {batch_index}/{len(loader)}", flush=True)
    tokens = torch.cat(original_parts)
    augmented = torch.cat(augmented_parts)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"paths": frame.image_path.tolist(), "tokens": tokens, "augmented": augmented}, CACHE)
    ENSEMBLE_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(encoder.backbone.state_dict(), ENSEMBLE_DIR / "backbone.pt")
    return tokens, augmented


class FocalLoss(nn.Module):
    def __init__(self, positive_weight: float, gamma: float = 1.5) -> None:
        super().__init__()
        self.register_buffer("positive_weight", torch.tensor([positive_weight], dtype=torch.float32))
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        base = nn.functional.binary_cross_entropy_with_logits(
            logits, targets, pos_weight=self.positive_weight, reduction="none"
        )
        probability = torch.sigmoid(logits)
        correct_probability = targets * probability + (1 - targets) * (1 - probability)
        return (((1 - correct_probability) ** self.gamma) * base).mean()


def auc(labels: np.ndarray, scores: np.ndarray) -> float:
    positive, negative = labels == 1, labels == 0
    if not positive.any() or not negative.any():
        return float("nan")
    ranks = pd.Series(scores).rank(method="average").to_numpy()
    return float((ranks[positive].sum() - positive.sum() * (positive.sum() + 1) / 2) / (positive.sum() * negative.sum()))


def average_precision(labels: np.ndarray, scores: np.ndarray) -> float:
    order = np.argsort(-scores)
    ordered = labels[order]
    if ordered.sum() == 0:
        return float("nan")
    precision = np.cumsum(ordered) / np.arange(1, len(ordered) + 1)
    return float((precision * ordered).sum() / ordered.sum())


def classification_metrics(labels: np.ndarray, scores: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    predicted = scores >= threshold
    tp = int(((predicted == 1) & (labels == 1)).sum())
    tn = int(((predicted == 0) & (labels == 0)).sum())
    fp = int(((predicted == 1) & (labels == 0)).sum())
    fn = int(((predicted == 0) & (labels == 1)).sum())
    return {
        "auroc": auc(labels, scores),
        "average_precision": average_precision(labels, scores),
        "accuracy": float((predicted == labels).mean()),
        "sensitivity": tp / max(tp + fn, 1),
        "specificity": tn / max(tn + fp, 1),
        "precision": tp / max(tp + fp, 1),
        "f1": 2 * tp / max(2 * tp + fp + fn, 1),
        "brier_score": float(np.mean((scores - labels) ** 2)),
        "positive_prevalence": float(labels.mean()),
        "majority_baseline_accuracy": float(max(labels.mean(), 1 - labels.mean())),
        "operating_threshold": float(threshold),
    }


def balanced_threshold(labels: np.ndarray, scores: np.ndarray) -> float:
    """Select the threshold maximizing sensitivity + specificity on OOF data."""
    candidates = np.unique(np.quantile(scores, np.linspace(0.02, 0.98, 193)))
    best_threshold, best_youden = 0.5, -math.inf
    for threshold in candidates:
        predicted = scores >= threshold
        tp = ((predicted == 1) & (labels == 1)).sum()
        tn = ((predicted == 0) & (labels == 0)).sum()
        fp = ((predicted == 1) & (labels == 0)).sum()
        fn = ((predicted == 0) & (labels == 1)).sum()
        youden = tp / max(tp + fn, 1) + tn / max(tn + fp, 1) - 1
        if youden > best_youden:
            best_threshold, best_youden = float(threshold), float(youden)
    return best_threshold


def predict(model: ImprovedXrayGraphTransformer, loader: DataLoader) -> dict[str, np.ndarray]:
    model.eval()
    values = {key: [] for key in ("future", "current", "kl", "pain", "change", "future_logit", "current_logit", "kl_pred", "pain_pred", "change_pred")}
    with torch.inference_mode():
        for tokens, kl, future, current, pain, change, _teacher in loader:
            output = model.forward_tokens(tokens)
            values["future"].append(future.numpy()); values["current"].append(current.numpy())
            values["kl"].append(kl.numpy()); values["pain"].append((pain * 10).numpy()); values["change"].append((change * 10).numpy())
            values["future_logit"].append(output["future_effusion_logit"].numpy())
            values["current_logit"].append(output["current_effusion_logit"].numpy())
            values["kl_pred"].append(output["kl_logits"].argmax(1).numpy())
            values["pain_pred"].append((output["pain"].clamp(0, 1) * 10).numpy())
            values["change_pred"].append((output["pain_change"].clamp(-1, 1) * 10).numpy())
    return {key: np.concatenate(parts) for key, parts in values.items()}


def fit_calibration(logits: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    tensor_logits = torch.tensor(logits, dtype=torch.float32)
    tensor_labels = torch.tensor(labels, dtype=torch.float32)
    scale = torch.tensor(1.0, requires_grad=True)
    bias = torch.tensor(0.0, requires_grad=True)
    optimizer = torch.optim.LBFGS([scale, bias], lr=0.1, max_iter=80)
    def closure():
        optimizer.zero_grad()
        loss = nn.functional.binary_cross_entropy_with_logits(scale * tensor_logits + bias, tensor_labels)
        loss.backward()
        return loss
    optimizer.step(closure)
    return float(scale.detach().clamp(0.05, 10)), float(bias.detach().clamp(-10, 10))


def sigmoid(values: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-np.clip(values, -30, 30)))


def train(image_root: Path, epochs: int, seed: int, force_features: bool) -> dict:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.set_num_threads(8)
    frame = build_manifest(image_root).reset_index(drop=True)
    frame["fold"] = grouped_folds(frame, 5, seed)
    tokens, augmented = extract_tokens(frame, batch_size=32, force=force_features)
    ENSEMBLE_DIR.mkdir(parents=True, exist_ok=True)
    oof = {key: np.zeros(len(frame), dtype=np.float32) for key in ("future", "current")}
    oof_kl = np.zeros(len(frame), dtype=np.int64)
    oof_pain = np.zeros(len(frame), dtype=np.float32)
    oof_change = np.zeros(len(frame), dtype=np.float32)
    fold_results = []

    for fold in range(5):
        train_indices = np.flatnonzero(frame.fold.to_numpy() != fold)
        valid_indices = np.flatnonzero(frame.fold.to_numpy() == fold)
        train_frame, valid_frame = frame.iloc[train_indices], frame.iloc[valid_indices]
        train_loader = DataLoader(TokenDataset(tokens[train_indices], augmented[train_indices], train_frame, True), batch_size=256, shuffle=True)
        valid_loader = DataLoader(TokenDataset(tokens[valid_indices], augmented[valid_indices], valid_frame, False), batch_size=512)
        model = ImprovedXrayGraphTransformer(pretrained=False); model.freeze_backbone()
        future_weight = (len(train_frame) - train_frame.future_effusion.sum()) / max(train_frame.future_effusion.sum(), 1)
        current_weight = (len(train_frame) - train_frame.current_effusion.sum()) / max(train_frame.current_effusion.sum(), 1)
        future_loss, current_loss = FocalLoss(float(future_weight)), FocalLoss(float(current_weight))
        counts = train_frame.kl_grade.value_counts().reindex(range(5), fill_value=1).to_numpy(float)
        kl_loss = nn.CrossEntropyLoss(weight=torch.tensor(len(train_frame) / (5 * counts), dtype=torch.float32))
        optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=7e-4, weight_decay=2e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        best_auc, best_state, patience = -1.0, None, 0
        for epoch in range(1, epochs + 1):
            model.train(); model.backbone.eval(); losses = []
            for batch in train_loader:
                token, kl, future, current, pain, change, teacher = batch
                output = model.forward_tokens(token)
                loss = (
                    kl_loss(output["kl_logits"], kl)
                    + 1.5 * future_loss(output["future_effusion_logit"], future)
                    + 0.9 * current_loss(output["current_effusion_logit"], current)
                    + 0.25 * nn.functional.binary_cross_entropy_with_logits(output["future_effusion_logit"], teacher)
                    + 0.45 * nn.functional.smooth_l1_loss(output["pain"], pain)
                    + 0.3 * nn.functional.smooth_l1_loss(output["pain_change"], change)
                )
                optimizer.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 2.0); optimizer.step()
                losses.append(float(loss.detach()))
            scheduler.step()
            validation = predict(model, valid_loader)
            score = auc(validation["future"], sigmoid(validation["future_logit"]))
            print(json.dumps({"fold": fold + 1, "epoch": epoch, "loss": np.mean(losses), "future_auc": score}), flush=True)
            if score > best_auc + 1e-4:
                best_auc, best_state, patience = score, copy.deepcopy(model.state_dict()), 0
            else:
                patience += 1
            if epoch >= 8 and patience >= 6:
                break
        model.load_state_dict(best_state)
        validation = predict(model, valid_loader)
        future_scale, future_bias = fit_calibration(validation["future_logit"], validation["future"])
        current_scale, current_bias = fit_calibration(validation["current_logit"], validation["current"])
        oof["future"][valid_indices] = sigmoid(future_scale * validation["future_logit"] + future_bias)
        oof["current"][valid_indices] = sigmoid(current_scale * validation["current_logit"] + current_bias)
        oof_kl[valid_indices] = validation["kl_pred"]
        oof_pain[valid_indices] = validation["pain_pred"]
        oof_change[valid_indices] = validation["change_pred"]
        head_state = {key: value for key, value in best_state.items() if not key.startswith("backbone.")}
        torch.save({"head_state": head_state, "future_calibration": [future_scale, future_bias], "current_calibration": [current_scale, current_bias]}, ENSEMBLE_DIR / f"fold_{fold + 1}.pt")
        fold_results.append({"fold": fold + 1, "validation_samples": len(valid_indices), "best_future_auc": best_auc})

    future_labels = frame.future_effusion.to_numpy()
    current_labels = frame.current_effusion.to_numpy()
    future_threshold = balanced_threshold(future_labels, oof["future"])
    current_threshold = balanced_threshold(current_labels, oof["current"])
    future_metrics = classification_metrics(future_labels, oof["future"], future_threshold)
    current_metrics = classification_metrics(current_labels, oof["current"], current_threshold)
    results = {
        "validation_method": "five-fold approximately stratified patient-grouped cross-validation",
        "matched_samples": int(len(frame)), "matched_patients": int(frame.patient_id.nunique()),
        "future_effusion": future_metrics, "current_effusion": current_metrics,
        "kl_accuracy": float((oof_kl == frame.kl_grade.to_numpy()).mean()),
        "pain_mae": float(np.abs(oof_pain - frame.pain_score.to_numpy()).mean()),
        "pain_change_mae": float(np.abs(oof_change - frame.pain_change.to_numpy()).mean()),
        "folds": fold_results,
    }
    validation_predictions = frame[["patient_id", "knee_side", "fold", "future_effusion", "current_effusion", "kl_grade"]].copy()
    validation_predictions["future_effusion_probability"] = oof["future"]
    validation_predictions["current_effusion_probability"] = oof["current"]
    validation_predictions["predicted_kl_grade"] = oof_kl
    validation_predictions.to_csv(ROOT / "outputs" / "oai_xray_grouped_oof_predictions.csv", index=False)
    METADATA.write_text(json.dumps({
        "model_type": "pretrained_resnet18_graph_transformer_ensemble",
        "architecture": "frozen pretrained ResNet-18 224px encoder + 2x2 anatomical graph + 2-layer Transformer + five-fold ensemble",
        "input_size": 224, "ensemble_size": 5, "future_horizon_months": 24,
        "training_supervision": "matched OAI X-rays, KL grades, same-visit clinical effusion presence, 24-month clinical effusion presence, pain outcomes",
        "effusion_label_definition": "positive when clinical bulge sign or patellar tap indicates effusion",
        "classification_thresholds": {"current_effusion": current_threshold, "future_effusion": future_threshold},
        "risk_thresholds": {"low_below": 0.35, "high_at_or_above": 0.65},
        "research_only": True,
    }, indent=2), encoding="utf-8")
    METRICS.write_text(json.dumps({"results": results}, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("image_root", type=Path)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force-features", action="store_true")
    arguments = parser.parse_args()
    train(arguments.image_root, arguments.epochs, arguments.seed, arguments.force_features)
