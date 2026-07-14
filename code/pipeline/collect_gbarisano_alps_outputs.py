from __future__ import annotations

import os
import argparse
import json
import re
from pathlib import Path

import pandas as pd


WORKDIR = Path(os.environ.get("UCSF_PROJECT_ROOT", str(Path(__file__).resolve().parents[2])))
DEFAULT_RUNS_DIR = WORKDIR / "radiomics_outputs" / "ucsf_alps" / "gbarisano_alps_runs"
DEFAULT_OUTDIR = WORKDIR / "radiomics_outputs" / "ucsf_alps_fsl"


def normalize_sample_id(value: object) -> str | None:
    text = "" if pd.isna(value) else str(value)
    match = re.search(r"UCSF-PDGM-(\d+)", text)
    if not match:
        return None
    return f"UCSF-PDGM-{int(match.group(1)):04d}"


def collect_runs(runs_dir: Path) -> pd.DataFrame:
    rows: list[dict] = []
    for csv_path in sorted(runs_dir.glob("*/alps.stat/alps.csv")):
        try:
            table = pd.read_csv(csv_path)
        except Exception as exc:
            rows.append(
                {
                    "sample_id": normalize_sample_id(csv_path),
                    "alps_status": "failed_to_read",
                    "alps_error_detail": str(exc),
                    "alps_source_csv": str(csv_path),
                }
            )
            continue
        if table.empty:
            rows.append(
                {
                    "sample_id": normalize_sample_id(csv_path),
                    "alps_status": "empty_output",
                    "alps_error_detail": "alps.csv contains no rows",
                    "alps_source_csv": str(csv_path),
                }
            )
            continue
        row = table.iloc[-1].to_dict()
        sample_id = normalize_sample_id(row.get("id")) or normalize_sample_id(csv_path)
        row["sample_id"] = sample_id
        row["alps_status"] = "success" if pd.notna(row.get("alps")) else "incomplete_metrics"
        row["alps_source_csv"] = str(csv_path)
        rows.append(row)
    if not rows:
        return pd.DataFrame(columns=["sample_id", "alps_status", "alps"])
    out = pd.DataFrame(rows)
    preferred = [
        "sample_id",
        "alps_status",
        "id",
        "scanner",
        "x_proj_L",
        "x_assoc_L",
        "y_proj_L",
        "z_assoc_L",
        "x_proj_R",
        "x_assoc_R",
        "y_proj_R",
        "z_assoc_R",
        "alps_L",
        "alps_R",
        "alps",
        "alps_source_csv",
        "alps_error_detail",
    ]
    return out[[c for c in preferred if c in out.columns] + [c for c in out.columns if c not in preferred]]


def main() -> int:
    parser = argparse.ArgumentParser(description="Collect gbarisano/FSL ALPS outputs into one CSV.")
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)

    results = collect_runs(args.runs_dir)
    for col in ["alps", "alps_L", "alps_R"]:
        if col in results.columns:
            results[col] = pd.to_numeric(results[col], errors="coerce")
    out_csv = args.outdir / "gbarisano_fsl_alps_features.csv"
    results.to_csv(out_csv, index=False)

    summary = {
        "runs_dir": str(args.runs_dir),
        "rows": int(len(results)),
        "success_rows": int(results["alps_status"].eq("success").sum()) if "alps_status" in results else 0,
        "valid_scalar_rows": int(pd.to_numeric(results.get("alps", pd.Series(dtype=float)), errors="coerce").notna().sum()),
        "output_csv": str(out_csv),
    }
    summary_path = args.outdir / "gbarisano_fsl_alps_collection_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
