"""Derive paper-ready metrics from saved grouped out-of-fold predictions."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OOF_PATH = ROOT / "outputs" / "oai_xray_grouped_oof_predictions.csv"


def confusion(labels: np.ndarray, predictions: np.ndarray, classes: int) -> np.ndarray:
    matrix = np.zeros((classes, classes), dtype=int)
    for actual, predicted in zip(labels, predictions):
        matrix[int(actual), int(predicted)] += 1
    return matrix


def main() -> None:
    frame = pd.read_csv(OOF_PATH)
    labels = frame["kl_grade"].to_numpy(int)
    predictions = frame["predicted_kl_grade"].to_numpy(int)
    matrix = confusion(labels, predictions, 5)
    per_class: dict[str, dict[str, float | int]] = {}
    for grade in range(5):
        true_positive = matrix[grade, grade]
        false_positive = matrix[:, grade].sum() - true_positive
        false_negative = matrix[grade, :].sum() - true_positive
        precision = true_positive / max(true_positive + false_positive, 1)
        recall = true_positive / max(true_positive + false_negative, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-12)
        per_class[str(grade)] = {
            "support": int(matrix[grade, :].sum()),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
        }

    weights = (np.arange(5)[:, None] - np.arange(5)[None, :]) ** 2 / 16
    observed = matrix / matrix.sum()
    expected = np.outer(matrix.sum(1), matrix.sum(0)) / matrix.sum() ** 2
    quadratic_kappa = 1 - (weights * observed).sum() / (weights * expected).sum()
    result: dict[str, object] = {
        "fold_counts": {str(key): int(value) for key, value in frame.fold.value_counts().sort_index().items()},
        "kl_confusion_matrix": matrix.tolist(),
        "kl_per_class": per_class,
        "kl_balanced_accuracy": float(np.mean(np.diag(matrix) / matrix.sum(1))),
        "kl_within_one_grade_accuracy": float((np.abs(labels - predictions) <= 1).mean()),
        "kl_mae": float(np.abs(labels - predictions).mean()),
        "kl_quadratic_weighted_kappa": float(quadratic_kappa),
    }

    thresholds = {"current": 0.16130331814289098, "future": 0.18923930943012238}
    for target, threshold in thresholds.items():
        target_labels = frame[f"{target}_effusion"].to_numpy(int)
        target_predictions = (frame[f"{target}_effusion_probability"].to_numpy() >= threshold).astype(int)
        result[f"{target}_confusion_matrix"] = confusion(target_labels, target_predictions, 2).tolist()

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
