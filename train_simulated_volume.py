"""Train a SEPARATE volume demo. Targets are invented, never clinical measurements.

Usage: .venv-codex/Scripts/python.exe train_simulated_volume.py
Existing clinical files and research checkpoints are read-only inputs.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import torch

from simulated_volume import DISCLAIMER, FEATURES, extract_features, file_hash, image_tensor, predict_features
from xray_inference import load_trained_xray_checkpoint

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs/simulation"
DATA = ROOT / "data/simulation"
MODEL = ROOT / "artifacts/simulation/fluid_volume_demo.json"


def synthetic_targets(rows: list[dict], seed=2026) -> np.ndarray:
    """Arbitrary demonstration coefficients and 0..40 mL range; no medical basis."""
    rng = np.random.default_rng(seed)
    values = []
    for row in rows:
        pain = float(row["pain_score"])
        future_pain = np.clip(pain + float(row["pain_change"]), 0, 10)
        kl = float(row["kl_grade"])
        current = 2 + 12 * float(row["current_effusion"]) + 0.8 * kl + 0.5 * pain + rng.normal(0, 1)
        future = 2 + 12 * float(row["future_effusion"]) + 0.8 * kl + 0.5 * future_pain + rng.normal(0, 1)
        values.append([current, future])
    return np.clip(np.asarray(values), 0, 40)


def train():
    torch.set_num_threads(2)
    source = ROOT / "data/xray_clinical_manifest.csv"
    protected = sorted((ROOT / "data/clinical_csv").rglob("*.csv")) + [
        source, ROOT / "artifacts/oai_kg_graph_transformer.pt",
        ROOT / "artifacts/oai_kg_graph_transformer.json", ROOT / "artifacts/oai_effusion_model.json",
    ]
    before = {p.relative_to(ROOT).as_posix(): file_hash(p) for p in protected}
    with source.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("No image-clinical manifest rows available.")
    split_ids = {split: {r["patient_id"] for r in rows if r["split"] == split}
                 for split in ("train", "validation", "test")}
    if any(not ids for ids in split_ids.values()):
        raise ValueError("All three data splits are required.")
    if any(split_ids[a] & split_ids[b] for a, b in (("train", "validation"), ("train", "test"), ("validation", "test"))):
        raise ValueError("Patient overlap across simulation splits.")
    missing = [r["image_path"] for r in rows if not Path(r["image_path"]).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} manifest images; first: {missing[0]}")
    y = synthetic_targets(rows)
    model, _ = load_trained_xray_checkpoint()
    parts = []
    for start in range(0, len(rows), 64):
        batch = torch.stack([image_tensor(r["image_path"]) for r in rows[start:start + 64]])
        parts.append(extract_features(model, batch))
        if start % 1024 == 0:
            print(f"Extracting frozen image features: {min(start + 64, len(rows))}/{len(rows)}", flush=True)
    x = np.concatenate(parts)
    masks = {s: np.array([r["split"] == s for r in rows]) for s in split_ids}
    train_x, train_y = x[masks["train"]], y[masks["train"]]
    mean, scale = train_x.mean(0), train_x.std(0)
    scale[scale < 1e-8] = 1.0
    design = np.column_stack([np.ones(len(train_x)), (train_x - mean) / scale])
    penalty = np.eye(design.shape[1]) * 10.0
    penalty[0, 0] = 0
    coefficients = np.linalg.solve(design.T @ design + penalty, design.T @ train_y)
    artifact = {
        "schema_version": 1, "synthetic_labels": True, "disclaimer": DISCLAIMER,
        "feature_names": FEATURES, "feature_mean": mean.tolist(), "feature_scale": scale.tolist(),
        "coefficients": coefficients.tolist(), "ridge_alpha": 10.0, "seed": 2026,
        "illustrative_output_bounds_ml": [0, 40], "nominal_horizon_months": 24,
        "encoder_sha256": before["artifacts/oai_kg_graph_transformer.pt"],
        "label_formula": "clip(2 + 12*presence + 0.8*KL + 0.5*pain + Normal(0,1), 0,40); future uses future presence and clip(pain+pain_change,0,10)",
        "label_formula_basis": "Arbitrary illustrative assumptions, NOT a validated volume conversion.",
        "visit_caveat": "Existing image manifest assumes baseline; image-visit provenance remains unverified.",
        "training_rows": len(train_x), "total_rows": len(rows),
        "evaluation_caveat": "Scores measure fit to synthetic targets only. They do not measure clinical fluid-volume accuracy; encoder/teacher provenance is inherited from the research prototype.",
    }
    predictions = predict_features(x, artifact)
    metrics = {}
    for split, mask in masks.items():
        metrics[split] = {
            "rows": int(mask.sum()),
            "synthetic_target_mae_ml_current_future": np.abs(predictions[mask] - y[mask]).mean(0).tolist(),
            "constant_training_mean_mae_ml_current_future": np.abs(train_y.mean(0) - y[mask]).mean(0).tolist(),
        }
    for directory in (OUT, DATA, MODEL.parent):
        directory.mkdir(parents=True, exist_ok=True)
    # Machine-learning intermediate, kept outside all real clinical CSV paths.
    with (DATA / "SYNTHETIC_volume_training.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = list(rows[0]) + ["synthetic_current_fluid_volume_ml", "synthetic_future_fluid_volume_ml", "label_source", "image_visit_status"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row, (current, future) in zip(rows, y):
            writer.writerow({**row, "synthetic_current_fluid_volume_ml": round(float(current), 5),
                             "synthetic_future_fluid_volume_ml": round(float(future), 5),
                             "label_source": "SYNTHETIC_FORMULA_NOT_MEASURED", "image_visit_status": "baseline_assumed_unverified"})
    after = {p.relative_to(ROOT).as_posix(): file_hash(p) for p in protected}
    if before != after:
        raise RuntimeError("Protected input hashes changed during simulation training.")
    artifact["synthetic_dataset_sha256"] = file_hash(DATA / "SYNTHETIC_volume_training.csv")
    MODEL.write_text(json.dumps(artifact, indent=2), encoding="utf-8")
    (OUT / "training_audit.json").write_text(json.dumps({
        "disclaimer": DISCLAIMER, "metrics": metrics, "original_inputs_unchanged": True,
        "protected_input_sha256": before,
    }, indent=2), encoding="utf-8")
    print(json.dumps({"training_rows": len(train_x), "total_synthetic_rows": len(rows), "metrics": metrics,
                      "original_inputs_unchanged": True, "disclaimer": DISCLAIMER}, indent=2), flush=True)


if __name__ == "__main__":
    train()
