from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd


WORKDIR = Path(__file__).resolve().parent
OUTPUT_DIR = WORKDIR / "radiomics_outputs" / "study_tables"

METADATA_CSV = Path(
    "/Users/rafaelchristodoulou/Library/CloudStorage/GoogleDrive-rafaelchristodoulou1999@gmail.com/"
    "My Drive/USCF Database/UCSF-PDGM-metadata_v5.csv"
)
ALPS_CSV = WORKDIR / "radiomics_outputs" / "ucsf_alps_python_full" / "alps_features.csv"
ALPS_ERRORS_JSONL = WORKDIR / "radiomics_outputs" / "ucsf_alps_python_full" / "alps_errors.jsonl"
ALPS_COHORT_CSV = WORKDIR / "radiomics_outputs" / "ucsf_alps" / "ucsf_alps_final_cohort.csv"
TUMOR_AWARE_MANIFEST_CSV = WORKDIR / "radiomics_outputs" / "ucsf_alps" / "tumor_aware_alps_manifest.csv"
RADIOMICS_CSV = WORKDIR / "radiomics_outputs" / "ucsf_drive_v5_complete_with_dti" / "radiomics_features.csv"


def normalize_sample_id(value: object) -> str | None:
    text = "" if pd.isna(value) else str(value)
    match = re.search(r"UCSF-PDGM-(\d+)", text)
    if not match:
        return None
    return f"UCSF-PDGM-{int(match.group(1)):04d}"


def read_alps_errors() -> pd.DataFrame:
    rows: list[dict[str, str]] = []
    if not ALPS_ERRORS_JSONL.exists():
        return pd.DataFrame(columns=["sample_id", "alps_error", "alps_error_detail"])

    with ALPS_ERRORS_JSONL.open() as handle:
        for line in handle:
            if not line.strip():
                continue
            obj = json.loads(line)
            stderr = str(obj.get("stderr", ""))
            detail_lines = [part.strip() for part in stderr.splitlines() if part.strip()]
            detail = detail_lines[-1] if detail_lines else str(obj.get("error", ""))
            rows.append(
                {
                    "sample_id": normalize_sample_id(obj.get("sample_id")),
                    "alps_error": str(obj.get("error", "")),
                    "alps_error_detail": detail,
                }
            )

    return pd.DataFrame(rows)


def add_prefixed_columns(df: pd.DataFrame, prefix: str, keep: set[str]) -> pd.DataFrame:
    renamed = {}
    for column in df.columns:
        if column not in keep and not column.startswith(prefix):
            renamed[column] = f"{prefix}{column}"
    return df.rename(columns=renamed)


def build_tables() -> dict[str, Path]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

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

    alps = pd.read_csv(ALPS_CSV)
    alps["sample_id"] = alps["sample_id"].map(normalize_sample_id)
    alps = add_prefixed_columns(alps, "alps_", {"sample_id", "alps", "alps_L", "alps_R"})

    errors = read_alps_errors()

    patient_alps = cohort.merge(alps, on="sample_id", how="left", validate="one_to_one")
    patient_alps = patient_alps.merge(errors, on="sample_id", how="left", validate="one_to_one")
    patient_alps = patient_alps.merge(clinical, on="sample_id", how="left", validate="one_to_one")
    patient_alps = patient_alps.merge(manifest, on="sample_id", how="left", validate="one_to_one")

    alps_row_present = patient_alps["alps_method"].notna() if "alps_method" in patient_alps.columns else patient_alps["alps"].notna()
    alps_valid = patient_alps["alps"].notna()
    alps_error_present = patient_alps["alps_error"].notna()
    patient_alps.insert(
        1,
        "alps_status",
        [
            "success"
            if valid
            else "incomplete_metrics"
            if present
            else "failed"
            if has_error
            else "not_attempted"
            for valid, present, has_error in zip(alps_valid, alps_row_present, alps_error_present)
        ],
    )
    patient_alps.insert(2, "alps_has_valid_scalar", alps_valid.astype(int))
    patient_alps.insert(3, "alps_has_output_row", alps_row_present.astype(int))
    patient_alps.insert(
        4,
        "alps_issue_detail",
        [
            ""
            if status == "success"
            else str(error_detail)
            if status == "failed"
            else "ALPS output row exists, but the combined ALPS scalar is missing; inspect ROI voxel counts and side-specific values."
            if status == "incomplete_metrics"
            else "No ALPS output row or error record found."
            for status, error_detail in zip(patient_alps["alps_status"], patient_alps["alps_error_detail"].fillna(""))
        ],
    )

    preferred_first = [
        "sample_id",
        "alps_status",
        "alps_has_valid_scalar",
        "alps_has_output_row",
        "alps_issue_detail",
        "alps",
        "alps_L",
        "alps_R",
        "alps_error",
        "alps_error_detail",
        "clinical_Sex",
        "clinical_Age at MRI",
        "clinical_WHO CNS Grade",
        "clinical_Final pathologic diagnosis (WHO 2021)",
        "clinical_MGMT status",
        "clinical_MGMT index",
        "clinical_1p/19q",
        "clinical_IDH",
        "clinical_1-dead 0-alive",
        "clinical_OS",
        "clinical_EOR",
        "clinical_Biopsy prior to imaging",
        "tumor_aware_exclude_recommended",
        "tumor_aware_exclude_reason",
    ]
    patient_alps = patient_alps[
        [column for column in preferred_first if column in patient_alps.columns]
        + [column for column in patient_alps.columns if column not in preferred_first]
    ]

    failed = patient_alps.loc[patient_alps["alps_status"].eq("failed")].copy()
    quality_issues = patient_alps.loc[~patient_alps["alps_status"].eq("success")].copy()

    radiomics = pd.read_csv(RADIOMICS_CSV)
    radiomics["sample_id"] = radiomics["sample_id"].map(normalize_sample_id)
    clinical_for_full = clinical.drop(columns=["clinical_ID"], errors="ignore")
    full = radiomics.merge(clinical_for_full, on="sample_id", how="left", validate="one_to_one")
    full = full.merge(
        patient_alps.drop(
            columns=[
                column
                for column in patient_alps.columns
                if column.startswith("clinical_") or column.startswith("alps_input_")
            ],
            errors="ignore",
        ),
        on="sample_id",
        how="left",
        validate="one_to_one",
    )
    full["alps_status"] = full["alps_status"].fillna("not_in_tumor_aware_alps_cohort")

    patient_path = OUTPUT_DIR / "ucsf_dti_alps_patient_level_with_clinical.csv"
    failed_path = OUTPUT_DIR / "ucsf_dti_alps_failed_cases.csv"
    quality_path = OUTPUT_DIR / "ucsf_dti_alps_quality_issues.csv"
    full_path = OUTPUT_DIR / "ucsf_full_study_radiomics_clinical_alps.csv.gz"
    summary_path = OUTPUT_DIR / "ucsf_dti_alps_summary.json"

    patient_alps.to_csv(patient_path, index=False)
    failed.to_csv(failed_path, index=False)
    quality_issues.to_csv(quality_path, index=False)
    full.to_csv(full_path, index=False, compression="gzip")

    summary = {
        "alps_patient_level_rows": int(len(patient_alps)),
        "alps_success_rows": int(patient_alps["alps_status"].eq("success").sum()),
        "alps_incomplete_metric_rows": int(patient_alps["alps_status"].eq("incomplete_metrics").sum()),
        "alps_failed_rows": int(patient_alps["alps_status"].eq("failed").sum()),
        "full_study_rows": int(len(full)),
        "full_study_columns": int(len(full.columns)),
        "radiomics_rows": int(len(radiomics)),
        "radiomics_columns": int(len(radiomics.columns)),
        "outputs": {
            "patient_alps_clinical_csv": str(patient_path),
            "failed_cases_csv": str(failed_path),
            "quality_issues_csv": str(quality_path),
            "full_study_radiomics_clinical_alps_csv_gz": str(full_path),
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2))

    return {
        "patient": patient_path,
        "failed": failed_path,
        "quality": quality_path,
        "full": full_path,
        "summary": summary_path,
    }


if __name__ == "__main__":
    for name, path in build_tables().items():
        print(f"{name}: {path}")
