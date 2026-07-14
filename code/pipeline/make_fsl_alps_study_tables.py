from __future__ import annotations

import os
import argparse
import json
from pathlib import Path

import pandas as pd

from collect_gbarisano_alps_outputs import normalize_sample_id
from make_ucsf_alps_study_tables import (
    METADATA_CSV,
    RADIOMICS_CSV,
    TUMOR_AWARE_MANIFEST_CSV,
    add_prefixed_columns,
)


WORKDIR = Path(os.environ.get("UCSF_PROJECT_ROOT", str(Path(__file__).resolve().parents[2])))
DEFAULT_ALPS_CSV = WORKDIR / "radiomics_outputs" / "ucsf_alps_fsl" / "gbarisano_fsl_alps_features.csv"
ALPS_COHORT_CSV = WORKDIR / "radiomics_outputs" / "ucsf_alps" / "ucsf_alps_final_cohort.csv"
DEFAULT_OUTDIR = WORKDIR / "radiomics_outputs" / "study_tables" / "fsl_alps_sensitivity"


def build_tables(alps_csv: Path, outdir: Path) -> dict[str, Path]:
    outdir.mkdir(parents=True, exist_ok=True)

    clinical = pd.read_csv(METADATA_CSV)
    clinical["sample_id"] = clinical["ID"].map(normalize_sample_id)
    clinical["_is_followup_metadata"] = clinical["ID"].astype(str).str.contains("_FU", case=False, regex=False)
    clinical = (
        clinical.sort_values(["sample_id", "_is_followup_metadata"])
        .drop_duplicates("sample_id", keep="first")
        .drop(columns=["_is_followup_metadata"])
    )
    clinical = add_prefixed_columns(clinical, "clinical_", {"sample_id"})

    cohort = pd.read_csv(ALPS_COHORT_CSV)
    cohort["sample_id"] = cohort["sample_id"].map(normalize_sample_id)
    cohort = add_prefixed_columns(cohort, "alps_input_", {"sample_id", "exclude_reason"})
    cohort = cohort.rename(columns={"exclude_reason": "alps_cohort_exclude_reason"})

    manifest = pd.read_csv(TUMOR_AWARE_MANIFEST_CSV)
    manifest["sample_id"] = manifest["sample_id"].map(normalize_sample_id)
    manifest = add_prefixed_columns(manifest, "tumor_aware_", {"sample_id"})

    alps = pd.read_csv(alps_csv)
    alps["sample_id"] = alps["sample_id"].map(normalize_sample_id)
    alps = add_prefixed_columns(alps, "alps_", {"sample_id", "alps", "alps_L", "alps_R", "alps_status"})

    patient_alps = cohort.merge(alps, on="sample_id", how="left", validate="one_to_one")
    patient_alps = patient_alps.merge(clinical, on="sample_id", how="left", validate="one_to_one")
    patient_alps = patient_alps.merge(manifest, on="sample_id", how="left", validate="one_to_one")

    alps_valid = pd.to_numeric(patient_alps["alps"], errors="coerce").notna()
    output_present = patient_alps["alps_source_csv"].notna() if "alps_source_csv" in patient_alps.columns else alps_valid
    patient_alps["alps_status"] = [
        "success" if valid else "incomplete_metrics" if present else "not_attempted"
        for valid, present in zip(alps_valid, output_present)
    ]
    patient_alps["alps_has_valid_scalar"] = alps_valid.astype(int)
    patient_alps["alps_has_output_row"] = output_present.astype(int)
    patient_alps["alps_issue_detail"] = [
        "" if status == "success" else "FSL/gbarisano output row exists but combined ALPS scalar is missing."
        if status == "incomplete_metrics"
        else "No FSL/gbarisano ALPS output found."
        for status in patient_alps["alps_status"]
    ]
    patient_alps["alps_method"] = "gbarisano_fsl_dtifit_flirt"
    patient_alps["alps_roi_radius_mm"] = 2.5

    radiomics = pd.read_csv(RADIOMICS_CSV)
    radiomics["sample_id"] = radiomics["sample_id"].map(normalize_sample_id)
    clinical_for_full = clinical.drop(columns=["clinical_ID"], errors="ignore")
    full = radiomics.merge(clinical_for_full, on="sample_id", how="left", validate="one_to_one")
    full = full.merge(
        patient_alps.drop(
            columns=[
                c
                for c in patient_alps.columns
                if c.startswith("clinical_") or c.startswith("alps_input_")
            ],
            errors="ignore",
        ),
        on="sample_id",
        how="left",
        validate="one_to_one",
    )
    full["alps_status"] = full["alps_status"].fillna("not_in_tumor_aware_alps_cohort")

    patient_path = outdir / "ucsf_fsl_dti_alps_patient_level_with_clinical.csv"
    full_path = outdir / "ucsf_full_study_radiomics_clinical_fsl_alps.csv.gz"
    summary_path = outdir / "ucsf_fsl_dti_alps_summary.json"
    patient_alps.to_csv(patient_path, index=False)
    full.to_csv(full_path, index=False, compression="gzip")

    summary = {
        "alps_csv": str(alps_csv),
        "patient_level_rows": int(len(patient_alps)),
        "alps_success_rows": int(patient_alps["alps_status"].eq("success").sum()),
        "full_study_rows": int(len(full)),
        "full_study_columns": int(len(full.columns)),
        "outputs": {
            "patient_alps_clinical_csv": str(patient_path),
            "full_study_radiomics_clinical_fsl_alps_csv_gz": str(full_path),
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return {"patient": patient_path, "full": full_path, "summary": summary_path}


def main() -> int:
    parser = argparse.ArgumentParser(description="Build UCSF study tables using FSL/gbarisano ALPS values.")
    parser.add_argument("--alps-csv", type=Path, default=DEFAULT_ALPS_CSV)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    args = parser.parse_args()
    for name, path in build_tables(args.alps_csv, args.outdir).items():
        print(f"{name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
