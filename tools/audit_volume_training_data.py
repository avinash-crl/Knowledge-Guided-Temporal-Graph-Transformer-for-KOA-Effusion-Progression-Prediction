"""Audit image/clinical links without inventing visits or volume targets.

This produces candidate links, NOT a volume-training dataset. No image is
extracted and no existing model or training manifest is overwritten.
"""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path, PurePosixPath
import re
import zipfile

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def audit(archive: Path, output: Path) -> dict:
    clinical = defaultdict(list)
    with (ROOT / "data/clinical_csv/oai_effusion_training.csv").open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            clinical[(row["patient_id"], row["knee_side"])].append({
                "visit_month": int(row["visit_month"]),
                "target_month": int(row["target_month"]),
                "current_presence": row["current_effusion"],
                "future_presence": row["target_effusion"],
            })

    records = []
    with zipfile.ZipFile(archive) as source:
        entries = [entry for entry in source.infolist() if not entry.is_dir()]
        extensions = Counter(PurePosixPath(entry.filename).suffix.lower() for entry in entries)
        for entry in entries:
            path = PurePosixPath(entry.filename)
            if path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}:
                continue
            match = re.fullmatch(r"(\d{7})([LR])", path.stem)
            patient, side = match.groups() if match else (None, None)
            records.append({
                "image_filename": entry.filename,
                "patient_id": patient,
                "knee_side": side,
                "source_class_folder": path.parent.name,
                "image_visit_month": None,
                "image_visit_date": None,
                "candidate_clinical_visits": clinical.get((patient, side), []),
                "current_fluid_volume_ml": None,
                "followup_fluid_volume_ml": None,
                "followup_measurement_date": None,
                "effusion_severity_grade": None,
                "training_eligible": False,
                "reason": "Image visit unverified; measured volume and severity targets not supplied",
            })

    # Read SAS variable descriptions as well as coded names: a name-only scan
    # could miss measurement fields. Candidate descriptions require review.
    label_inventory = {}
    for path in sorted((ROOT / "data/clinical_sas").glob("*.sas7bdat")):
        reader = pd.read_sas(path, format="sas7bdat", iterator=True, encoding="latin1")
        try:
            label_inventory[path.name] = [
                {"column": col.name, "label": str(col.label)} for col in reader.columns
                if re.search(r"effusion|fluid|synov|volume|aspirat", str(col.label), re.I)
            ]
        finally:
            reader.close()

    summary = {
        "archive": str(archive.resolve()),
        "file_extensions": dict(extensions),
        "image_count": len(records),
        "parseable_patient_knee_count": sum(r["patient_id"] is not None for r in records),
        "candidate_patient_knee_matches": sum(bool(r["candidate_clinical_visits"]) for r in records),
        "verified_image_visits": 0,
        "volume_training_rows": 0,
        "severity_training_rows": 0,
        "status": "BLOCKED_PENDING_MEASUREMENTS_AND_IMAGE_VISIT_METADATA",
        "warning": "Candidate ID/side links are not verified same-visit matches. Existing baseline assumption is not verified by image filenames. Clinical presence and KL classes are not fluid volumes or effusion severity grades.",
        "sas_measurement_label_inventory": label_inventory,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (output / "candidate_image_links.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/volume_training_audit")
    args = parser.parse_args()
    print(json.dumps(audit(args.archive, args.output_dir), indent=2))
