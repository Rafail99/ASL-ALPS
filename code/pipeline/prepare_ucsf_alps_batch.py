#!/usr/bin/env python3
"""Prepare a tumor-aware UCSF-PDGM ALPS cohort and batch runner."""

from __future__ import annotations

import csv
import re
from pathlib import Path

import pandas as pd


WORKSPACE = Path(__file__).resolve().parent
DATA_ROOT = Path(
    "/Users/rafaelchristodoulou/Library/CloudStorage/"
    "GoogleDrive-rafaelchristodoulou1999@gmail.com/My Drive/USCF Database/"
    "PKG_UCSF_PDGM_Version_5/UCSF-PDGM-v5"
)
CLINICAL = Path(
    "/Users/rafaelchristodoulou/Library/CloudStorage/"
    "GoogleDrive-rafaelchristodoulou1999@gmail.com/My Drive/USCF Database/"
    "UCSF-PDGM-metadata_v5.csv"
)
ALPS_MANIFEST = WORKSPACE / "radiomics_outputs" / "ucsf_alps" / "tumor_aware_alps_manifest.csv"
BVAL = WORKSPACE / "alps_inputs" / "UCSF-PDGM_DTI.bval"
ALPS_SCRIPT = WORKSPACE / "gbarisano_alps" / "alps.sh"
OUTDIR = WORKSPACE / "radiomics_outputs" / "ucsf_alps"
FINAL_COHORT = OUTDIR / "ucsf_alps_final_cohort.csv"
COMMANDS = OUTDIR / "alps_commands.txt"
RUNNER = WORKSPACE / "run_ucsf_alps_174.sh"


def normalize_ucsf_id(value: object) -> str | None:
    match = re.search(r"UCSF-PDGM-(\d+)", str(value))
    if not match:
        return None
    return f"UCSF-PDGM-{int(match.group(1)):04d}"


def shell_quote(value: Path | str) -> str:
    text = str(value)
    return "'" + text.replace("'", "'\"'\"'") + "'"


def main() -> int:
    clinical = pd.read_csv(CLINICAL)
    clinical["sample_id"] = clinical["ID"].map(normalize_ucsf_id)
    clinical = clinical.dropna(subset=["sample_id"]).drop_duplicates("sample_id")

    alps = pd.read_csv(ALPS_MANIFEST)
    cohort = alps.loc[alps["exclude_recommended"] == 0].copy()
    cohort = cohort.merge(clinical, on="sample_id", how="left", suffixes=("", "_clinical"))
    cohort = cohort.sort_values("sample_id")

    rows = []
    commands = []
    for _, row in cohort.iterrows():
        sample_id = row["sample_id"]
        sample_dir = DATA_ROOT / f"{sample_id}_nifti"
        dwi = sample_dir / f"{sample_id}_DTI_eddy_noreg.nii.gz"
        bvec = sample_dir / f"{sample_id}_DTI_eddy.eddy_rotated_bvecs"
        case_outdir = OUTDIR / "gbarisano_alps_runs" / sample_id
        rows.append(
            {
                "sample_id": sample_id,
                "dwi": str(dwi),
                "bval": str(BVAL),
                "rotated_bvec": str(bvec),
                "alps_output_dir": str(case_outdir),
                "WHO_CNS_Grade": row.get("WHO CNS Grade", ""),
                "diagnosis": row.get("Final pathologic diagnosis (WHO 2021)", ""),
                "IDH": row.get("IDH", ""),
                "OS": row.get("OS", ""),
                "dead_alive": row.get("1-dead 0-alive", ""),
                "EOR": row.get("EOR", ""),
                "MGMT_status": row.get("MGMT status", ""),
                "exclude_reason": row.get("exclude_reason", ""),
            }
        )
        commands.append(
            "bash "
            + shell_quote(ALPS_SCRIPT)
            + " -a "
            + shell_quote(dwi)
            + " -b "
            + shell_quote(BVAL)
            + " -c "
            + shell_quote(bvec)
            + " -d 0 -e 0 -r 2.5 -t 1 -w 0 -f 1 -o "
            + shell_quote(case_outdir)
        )

    OUTDIR.mkdir(parents=True, exist_ok=True)
    with FINAL_COHORT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    COMMANDS.write_text("\n".join(commands) + "\n", encoding="utf-8")

    runner = f"""#!/usr/bin/env bash
set -euo pipefail

WORKSPACE={shell_quote(WORKSPACE)}
COMMANDS={shell_quote(COMMANDS)}
LOGDIR={shell_quote(OUTDIR / "logs")}
mkdir -p "$LOGDIR" {shell_quote(OUTDIR / "gbarisano_alps_runs")}

missing=0
for cmd in fslmaths flirt dtifit fslstats; do
  if ! command -v "$cmd" >/dev/null 2>&1; then
    echo "Missing required FSL command: $cmd" >&2
    missing=1
  fi
done
if [[ -z "${{FSLDIR:-}}" ]]; then
  echo "Missing FSLDIR environment variable." >&2
  missing=1
fi
if [[ "$missing" -ne 0 ]]; then
  echo "Install/configure FSL before running this exact Springer-style ALPS batch." >&2
  exit 2
fi

cd "$WORKSPACE"
total=$(wc -l < "$COMMANDS" | tr -d ' ')
i=0
while IFS= read -r command_line; do
  [[ -z "$command_line" ]] && continue
  i=$((i + 1))
  sample_id=$(printf "%s" "$command_line" | sed -n "s/.*gbarisano_alps_runs\\/\\(UCSF-PDGM-[0-9][0-9][0-9][0-9]\\).*/\\1/p")
  done_file={shell_quote(OUTDIR / "gbarisano_alps_runs")}/"$sample_id"/alps.stat/alps.csv
  if [[ -s "$done_file" ]]; then
    echo "[$i/$total] $sample_id already complete"
    continue
  fi
  echo "[$i/$total] Running $sample_id"
  bash -lc "$command_line" 2>&1 | tee -a "$LOGDIR/${{sample_id}}.log"
done < "$COMMANDS"
"""
    RUNNER.write_text(runner, encoding="utf-8")
    RUNNER.chmod(0o755)

    idhwt_gbm = cohort["Final pathologic diagnosis (WHO 2021)"].astype(str).str.lower().str.contains(
        "glioblastoma"
    ) & cohort["IDH"].astype(str).str.lower().str.contains("wildtype")
    print(f"final_alps_cohort={len(cohort)}")
    print(f"final_idhwt_gbm={int(idhwt_gbm.sum())}")
    print(f"cohort_csv={FINAL_COHORT}")
    print(f"commands={COMMANDS}")
    print(f"runner={RUNNER}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
