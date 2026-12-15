"""Convert OAI MRI assessment ASCII tables into valid CSV training data.

The OAI ASCII exports are pipe-delimited even though some values contain commas.
This script deliberately uses ``sep='|'`` and builds clean MOAKS effusion targets.
Effusion values are ordinal MOAKS grades (0-3), not fluid volume in mL.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd


VISIT_MONTHS = {"00": 0, "01": 12, "03": 24, "05": 36, "06": 48, "08": 72, "10": 96}
MOAKS_PATTERN = re.compile(r"kMRI_SQ_MOAKS_BICL(?P<visit>00|01|03|05|06|08|10)\.txt$", re.I)

# Published MOAKS_ES grade-stratified MRI volume distributions (mL). These
# values are population summaries, not a deterministic clinical conversion.
# Source: Deep learning-based quantification of knee effusion-synovitis volume
# on MRI – Technique development and validation, Osteoarthritis and Cartilage
# (2026), Table 2: https://doi.org/10.1016/j.joca.2026.06.007
MOAKS_VOLUME_STATS = {
    0: {"median": 2.20, "q1": 1.34, "q3": 3.78},
    1: {"median": 4.49, "q1": 2.96, "q3": 6.80},
    2: {"median": 11.99, "q1": 7.57, "q3": 17.35},
    3: {"median": 25.10, "q1": 17.42, "q3": 34.61},
}


def read_oai_ascii(path: Path) -> pd.DataFrame:
    """Read one OAI pipe-separated ASCII table without guessing the delimiter."""
    frame = pd.read_csv(path, sep="|", dtype=str, encoding="latin1", low_memory=False)
    frame.columns = [str(column).strip() for column in frame.columns]
    if len(frame.columns) < 2:
        raise ValueError(f"{path.name} did not produce multiple pipe-delimited columns")
    return frame


def numeric_grade(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series.str.extract(r"^\s*(-?\d+(?:\.\d+)?)", expand=False), errors="coerce")
    return values.where(values.between(0, 3))


def normalize_side(series: pd.Series) -> pd.Series:
    values = series.astype("string").str.extract(r"^\s*([12])", expand=False)
    return pd.to_numeric(values, errors="coerce").astype("Int64")


def build_effusion_labels(moaks_tables: list[tuple[str, pd.DataFrame]]) -> pd.DataFrame:
    labels: list[pd.DataFrame] = []
    for visit, frame in moaks_tables:
        frame = frame.rename(columns={column: column.upper() for column in frame.columns})
        effusion_column = f"V{visit}MEFFWK"
        synovitis_column = f"V{visit}MSYIC"
        required = {"ID", "SIDE", effusion_column}
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"Visit {visit} is missing columns: {sorted(missing)}")

        label = pd.DataFrame(
            {
                "patient_id": frame["ID"].astype("string").str.strip(),
                "knee_side": normalize_side(frame["SIDE"]),
                "read_project": (
                    frame["READPRJ"].astype("string").str.strip()
                    if "READPRJ" in frame.columns
                    else pd.Series("unknown", index=frame.index, dtype="string")
                ),
                "visit_code": f"V{visit}",
                "visit_month": VISIT_MONTHS[visit],
                "effusion_grade": numeric_grade(frame[effusion_column]),
                "synovitis_grade": (
                    numeric_grade(frame[synovitis_column])
                    if synovitis_column in frame.columns
                    else pd.Series(pd.NA, index=frame.index, dtype="Float64")
                ),
            }
        )
        labels.append(label.dropna(subset=["patient_id", "knee_side", "effusion_grade"]))

    result = pd.concat(labels, ignore_index=True)
    result["effusion_grade"] = result["effusion_grade"].astype("Int64")
    result["synovitis_grade"] = result["synovitis_grade"].astype("Int64")
    result["estimated_effusion_volume_ml"] = result["effusion_grade"].map(
        {grade: stats["median"] for grade, stats in MOAKS_VOLUME_STATS.items()}
    )
    result["estimated_volume_q1_ml"] = result["effusion_grade"].map(
        {grade: stats["q1"] for grade, stats in MOAKS_VOLUME_STATS.items()}
    )
    result["estimated_volume_q3_ml"] = result["effusion_grade"].map(
        {grade: stats["q3"] for grade, stats in MOAKS_VOLUME_STATS.items()}
    )
    result["volume_value_type"] = "grade-derived population median; not measured"
    return result.sort_values(["read_project", "patient_id", "knee_side", "visit_month"])


def build_project22_progression(labels: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    project = labels.loc[labels["read_project"] == "22"].copy()
    project = project.drop_duplicates(["patient_id", "knee_side", "visit_month"], keep="first")
    long_table = project.sort_values(["patient_id", "knee_side", "visit_month"])

    effusion = project.pivot(index=["patient_id", "knee_side"], columns="visit_month", values="effusion_grade")
    synovitis = project.pivot(index=["patient_id", "knee_side"], columns="visit_month", values="synovitis_grade")
    progression = pd.DataFrame(index=effusion.index)
    for month in (0, 12, 24):
        progression[f"effusion_grade_{month}m"] = effusion.get(month)
        progression[f"synovitis_grade_{month}m"] = synovitis.get(month)
        progression[f"estimated_effusion_volume_ml_{month}m"] = progression[
            f"effusion_grade_{month}m"
        ].map({grade: stats["median"] for grade, stats in MOAKS_VOLUME_STATS.items()})
    progression = progression.reset_index()
    progression["effusion_change_0_to_24m"] = (
        progression["effusion_grade_24m"] - progression["effusion_grade_0m"]
    )
    progression["effusion_progressed_24m"] = (
        progression["effusion_change_0_to_24m"] > 0
    ).astype("Int64")
    progression["volume_value_type"] = "grade-derived population median; not measured"
    return long_table, progression


def convert(source: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    tables_dir = destination / "all_tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    manifest: list[dict[str, object]] = []
    moaks_tables: list[tuple[str, pd.DataFrame]] = []
    for source_file in sorted(source.rglob("*.txt")):
        try:
            frame = read_oai_ascii(source_file)
        except Exception as exc:
            manifest.append(
                {"source_file": str(source_file.relative_to(source)), "status": "skipped", "reason": str(exc)}
            )
            continue

        relative = source_file.relative_to(source).with_suffix(".csv")
        output_file = tables_dir / relative
        output_file.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(output_file, index=False, encoding="utf-8")
        manifest.append(
            {
                "source_file": str(source_file.relative_to(source)),
                "output_file": str(output_file.relative_to(destination)),
                "status": "converted",
                "rows": len(frame),
                "columns": len(frame.columns),
            }
        )

        match = MOAKS_PATTERN.match(source_file.name)
        if match:
            moaks_tables.append((match.group("visit"), frame))

    if not moaks_tables:
        raise RuntimeError("No MOAKS BICL tables were found in the source directory")

    labels = build_effusion_labels(moaks_tables)
    project22_long, project22_progression = build_project22_progression(labels)
    labels.to_csv(destination / "effusion_labels_all_projects.csv", index=False)
    project22_long.to_csv(destination / "effusion_labels_project22_long.csv", index=False)
    project22_progression.to_csv(destination / "effusion_progression_project22.csv", index=False)
    pd.DataFrame(manifest).to_csv(destination / "conversion_manifest.csv", index=False)

    complete = project22_progression.dropna(subset=["effusion_grade_0m", "effusion_grade_12m", "effusion_grade_24m"])
    print(f"Converted tables: {sum(item['status'] == 'converted' for item in manifest)}")
    print(f"All valid effusion labels: {len(labels)}")
    print(f"Project 22 longitudinal rows: {len(project22_long)}")
    print(f"Project 22 unique knees: {len(project22_progression)}")
    print(f"Project 22 knees complete at 0/12/24 months: {len(complete)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=Path("data/mri_assessment/raw"))
    parser.add_argument("--output", type=Path, default=Path("data/mri_assessment/clean_csv"))
    args = parser.parse_args()
    convert(args.source.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
