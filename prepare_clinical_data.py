"""Convert OAI clinical transport files into CSV tables for model preparation.

OAI ``AllClinical*.xpt`` downloads may be SAS CPORT archives.  CPORT is not
the same as the open XPORT table format supported by ``pandas.read_sas``.
These archives must first be unpacked by SAS ``PROC CIMPORT``.  This module
handles ordinary XPORT files directly and generates/runs the required SAS
program for CPORT files.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path

import pandas as pd


CPORT_MARKER = b"**COMPRESSED**"


def is_cport_archive(path: str | Path) -> bool:
    """Return True when a transport file has the SAS CPORT header."""
    with Path(path).open("rb") as stream:
        return CPORT_MARKER in stream.read(80)


def discover_xpt_files(source_dir: str | Path) -> list[Path]:
    """Find XPT files case-insensitively in deterministic name order."""
    source = Path(source_dir)
    files = sorted(
        (path for path in source.iterdir() if path.is_file() and path.suffix.lower() == ".xpt"),
        key=lambda path: path.name.lower(),
    )
    if not files:
        raise FileNotFoundError(f"No .xpt files found in {source.resolve()}")
    return files


def _sas_string(path: Path) -> str:
    """Quote a path for a SAS string literal."""
    return str(path.resolve()).replace("'", "''").replace("\\", "/")


def build_cport_sas_program(cport_files: list[Path], output_dir: Path) -> str:
    """Build SAS code that imports all CPORT archives and exports their tables."""
    sas_library = output_dir.resolve() / "sas_tables"
    sas_library.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    imports = []
    for index, path in enumerate(cport_files, start=1):
        imports.append(
            f"filename cport{index} '{_sas_string(path)}';\n"
            f"proc cimport infile=cport{index} library=outlib; run;\n"
            f"filename cport{index} clear;"
        )

    return f"""options validmemname=extend;
libname outlib '{_sas_string(sas_library)}';

{chr(10).join(imports)}

proc sql noprint;
  select memname into :dataset_names separated by '|'
  from dictionary.tables
  where libname = 'OUTLIB' and memtype = 'DATA';
quit;

%macro export_all;
  %local index dataset count;
  %let count=%sysfunc(countw(%superq(dataset_names),|));
  %do index=1 %to &count;
    %let dataset=%qscan(%superq(dataset_names),&index,|);
    proc export data=outlib."&dataset"n
      outfile='{_sas_string(output_dir)}/&dataset..csv'
      dbms=csv replace;
    run;
  %end;
%mend;
%export_all;

libname outlib clear;
"""


def convert_standard_xport(path: Path, output_dir: Path) -> Path:
    """Convert a standards-compliant XPORT table directly with pandas."""
    output_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.read_sas(path, format="xport", encoding="utf-8")
    destination = output_dir / f"{path.stem}.csv"
    frame.to_csv(destination, index=False)
    return destination


def convert_sas7bdat(path: Path, output_dir: Path) -> Path:
    """Convert a SAS data set restored from CPORT into a UTF-8 CSV file."""
    output_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.read_sas(path, format="sas7bdat", encoding="latin-1")
    destination = output_dir / f"{path.stem}.csv"
    frame.to_csv(destination, index=False, encoding="utf-8")
    return destination


def convert_sas7bdat_directory(source_dir: str | Path, output_dir: str | Path) -> list[Path]:
    """Convert every restored SAS table in a directory to CSV."""
    source = Path(source_dir)
    files = sorted(source.glob("*.sas7bdat"), key=lambda path: path.name.lower())
    if not files:
        raise FileNotFoundError(f"No .sas7bdat files found in {source.resolve()}")
    return [convert_sas7bdat(path, Path(output_dir)) for path in files]


def run_sas_program(program_path: Path, sas_executable: str | Path) -> None:
    """Run generated CIMPORT code using a local SAS executable."""
    executable = shutil.which(str(sas_executable)) or str(Path(sas_executable).resolve())
    if not Path(executable).exists() and shutil.which(executable) is None:
        raise FileNotFoundError(f"SAS executable not found: {sas_executable}")
    log_path = program_path.with_suffix(".log")
    listing_path = program_path.with_suffix(".lst")
    completed = subprocess.run(
        [executable, "-sysin", str(program_path), "-log", str(log_path), "-print", str(listing_path)],
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(f"SAS conversion failed. Review {log_path}")
    log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
    if "ERROR:" in log_text:
        raise RuntimeError(f"SAS reported an error. Review {log_path}")


def combine_csv_tables(output_dir: str | Path) -> Path | None:
    """Combine exported tables using the union of columns and source provenance."""
    output = Path(output_dir)
    destination = output / "all_clinical_combined.csv"
    csv_files = sorted(path for path in output.glob("*.csv") if path != destination)
    if not csv_files:
        return None
    frames = []
    for path in csv_files:
        frame = pd.read_csv(path, low_memory=False)
        frame.insert(0, "source_table", path.stem)
        frames.append(frame)
    pd.concat(frames, ignore_index=True, sort=False).to_csv(destination, index=False)
    return destination


def convert_directory(
    source_dir: str | Path,
    output_dir: str | Path,
    sas_executable: str | Path | None = None,
) -> list[Path]:
    """Convert all transports, generating a SAS program when CPORT is present."""
    files = discover_xpt_files(source_dir)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    converted = [convert_standard_xport(path, output) for path in files if not is_cport_archive(path)]
    cport_files = [path for path in files if is_cport_archive(path)]
    if cport_files:
        program_path = output / "convert_cport.sas"
        program_path.write_text(build_cport_sas_program(cport_files, output), encoding="utf-8")
        if sas_executable:
            run_sas_program(program_path, sas_executable)
            converted.extend(sorted(output.glob("*.csv")))
        else:
            raise RuntimeError(
                f"Found {len(cport_files)} SAS CPORT archive(s). Generated {program_path}. "
                "Install SAS and rerun with --sas-executable, or run this .sas file in SAS Studio."
            )
    return sorted(set(converted))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source_dir", type=Path, help="Directory containing AllClinical*.xpt")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data") / "clinical_csv",
        help="CSV output directory (default: data/clinical_csv)",
    )
    parser.add_argument("--sas-executable", help="Path/name of sas.exe for automatic CPORT import")
    parser.add_argument(
        "--sas7bdat",
        action="store_true",
        help="Convert restored .sas7bdat files instead of XPT/CPORT transports",
    )
    parser.add_argument("--combine", action="store_true", help="Create all_clinical_combined.csv")
    args = parser.parse_args()

    try:
        converted = (
            convert_sas7bdat_directory(args.source_dir, args.output_dir)
            if args.sas7bdat
            else convert_directory(args.source_dir, args.output_dir, args.sas_executable)
        )
    except RuntimeError as error:
        print(error)
        raise SystemExit(2) from error

    if args.combine:
        combined = combine_csv_tables(args.output_dir)
        if combined:
            print(f"Combined CSV: {combined.resolve()}")
    print(f"Converted {len(converted)} CSV table(s) into {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
