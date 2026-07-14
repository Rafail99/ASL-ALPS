from __future__ import annotations

import json
import math
import os
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import optimize, stats

from test_high_asl_low_alps_hypothesis import (
    ASL_HETEROGENEITY_FEATURES,
    ASL_INTENSITY_FEATURES,
    EVENT_COL,
    TIME_COL,
    make_core_covariates,
    mean_z_score,
    zscore_from_train,
)


WORKDIR = Path(os.environ.get("UCSF_PROJECT_ROOT", str(Path(__file__).resolve().parents[2])))
DATA_PATH = Path(
    os.environ.get(
        "UCSF_FSL_STUDY_DATA_PATH",
        str(
            WORKDIR
            / "radiomics_outputs"
            / "study_tables"
            / "fsl_alps_sensitivity"
            / "ucsf_full_study_radiomics_clinical_fsl_alps.csv.gz"
        ),
    )
)
OUTDIR = Path(
    os.environ.get(
        "UCSF_CONTRALATERAL_ALPS_OUTDIR",
        str(WORKDIR / "radiomics_outputs" / "study_tables" / "fsl_alps_contralateral"),
    )
)


def parse_center_x(value: object) -> float | None:
    if pd.isna(value):
        return None
    parts = str(value).split(",")
    if not parts:
        return None
    try:
        return float(parts[0])
    except ValueError:
        return None


def infer_midline_x(row: pd.Series, shape_x: int) -> float:
    left_cols = ["tumor_aware_left_scr_proj_center_ijk", "tumor_aware_left_slf_assoc_center_ijk"]
    right_cols = ["tumor_aware_right_scr_proj_center_ijk", "tumor_aware_right_slf_assoc_center_ijk"]
    left_x = [parse_center_x(row.get(col)) for col in left_cols]
    right_x = [parse_center_x(row.get(col)) for col in right_cols]
    left_x = [x for x in left_x if x is not None and np.isfinite(x)]
    right_x = [x for x in right_x if x is not None and np.isfinite(x)]
    if left_x and right_x:
        return float((np.mean(left_x) + np.mean(right_x)) / 2.0)
    return float((shape_x - 1) / 2.0)


def tumor_laterality_from_segmentation(row: pd.Series) -> dict[str, object]:
    seg_path = row.get("tumor_aware_tumor_segmentation")
    sample_id = row.get("sample_id", "")
    base = {
        "sample_id": sample_id,
        "segmentation_readable": False,
        "tumor_voxels": 0,
        "tumor_centroid_x": np.nan,
        "tumor_min_x": np.nan,
        "tumor_max_x": np.nan,
        "tumor_midline_x": np.nan,
        "tumor_left_fraction": np.nan,
        "tumor_right_fraction": np.nan,
        "tumor_side_strict80": "unavailable",
        "tumor_side_majority60": "unavailable",
        "tumor_side_majority": "unavailable",
        "tumor_crosses_midline": "",
        "tumor_laterality_issue": "",
    }
    if pd.isna(seg_path) or not str(seg_path):
        base["tumor_laterality_issue"] = "missing_segmentation_path"
        return base
    path = Path(str(seg_path))
    if not path.exists():
        base["tumor_laterality_issue"] = "segmentation_path_not_found"
        return base
    try:
        img = nib.load(str(path))
        data = np.asanyarray(img.dataobj)
    except Exception as exc:  # pragma: no cover - diagnostic path
        base["tumor_laterality_issue"] = f"segmentation_read_failed:{type(exc).__name__}"
        return base
    mask = np.isfinite(data) & (data > 0)
    voxels = int(mask.sum())
    base["segmentation_readable"] = True
    base["tumor_voxels"] = voxels
    if voxels == 0:
        base["tumor_laterality_issue"] = "empty_tumor_mask"
        return base

    x_coords = np.where(mask)[0]
    midline_x = infer_midline_x(row, mask.shape[0])
    left_count = int((x_coords > midline_x).sum())
    right_count = int((x_coords <= midline_x).sum())
    left_fraction = left_count / voxels
    right_fraction = right_count / voxels
    centroid_x = float(x_coords.mean())
    min_x = int(x_coords.min())
    max_x = int(x_coords.max())

    def side_for_threshold(threshold: float) -> str:
        if left_fraction >= threshold:
            return "left"
        if right_fraction >= threshold:
            return "right"
        return "bilateral_midline"

    majority_side = "left" if left_fraction > right_fraction else "right"
    base.update(
        {
            "tumor_centroid_x": centroid_x,
            "tumor_min_x": min_x,
            "tumor_max_x": max_x,
            "tumor_midline_x": midline_x,
            "tumor_left_fraction": left_fraction,
            "tumor_right_fraction": right_fraction,
            "tumor_side_strict80": side_for_threshold(0.80),
            "tumor_side_majority60": side_for_threshold(0.60),
            "tumor_side_majority": majority_side,
            "tumor_crosses_midline": bool(min_x <= midline_x < max_x),
            "tumor_laterality_issue": "",
        }
    )
    return base


def side_margin_clean(row: pd.Series, alps_side: str) -> bool:
    prefix = "left" if alps_side == "L" else "right"
    cols = [
        f"tumor_aware_{prefix}_scr_proj_direct_overlap_voxels",
        f"tumor_aware_{prefix}_scr_proj_margin_overlap_voxels",
        f"tumor_aware_{prefix}_slf_assoc_direct_overlap_voxels",
        f"tumor_aware_{prefix}_slf_assoc_margin_overlap_voxels",
    ]
    vals = [pd.to_numeric(pd.Series([row.get(col)]), errors="coerce").iloc[0] for col in cols]
    return all((not np.isfinite(v)) or v == 0 for v in vals)


def assign_lateralized_alps(df: pd.DataFrame, side_col: str, require_margin_clean: bool) -> pd.DataFrame:
    out = df.copy()
    contra = []
    ipsi = []
    contra_side = []
    ipsi_side = []
    valid = []
    issue = []
    for _, row in out.iterrows():
        tumor_side = str(row.get(side_col, "unavailable"))
        if tumor_side == "left":
            c_side, i_side = "R", "L"
        elif tumor_side == "right":
            c_side, i_side = "L", "R"
        else:
            c_side, i_side = "", ""
        contra_side.append(c_side)
        ipsi_side.append(i_side)
        c_val = row.get(f"alps_{c_side}", np.nan) if c_side else np.nan
        i_val = row.get(f"alps_{i_side}", np.nan) if i_side else np.nan
        contra.append(c_val)
        ipsi.append(i_val)
        scalar_ok = np.isfinite(pd.to_numeric(pd.Series([c_val]), errors="coerce").iloc[0])
        if not c_side:
            valid.append(False)
            issue.append("no_unilateral_tumor_side")
        elif require_margin_clean and not side_margin_clean(row, c_side):
            valid.append(False)
            issue.append("contralateral_roi_margin_overlap")
        elif not scalar_ok:
            valid.append(False)
            issue.append("missing_contralateral_alps")
        else:
            valid.append(True)
            issue.append("")

    out["contralateral_alps_side"] = contra_side
    out["ipsilateral_alps_side"] = ipsi_side
    out["contralateral_alps"] = pd.to_numeric(pd.Series(contra, index=out.index), errors="coerce")
    out["ipsilateral_alps"] = pd.to_numeric(pd.Series(ipsi, index=out.index), errors="coerce")
    out["contralateral_alps_valid"] = valid
    out["contralateral_alps_issue"] = issue
    return out


def fit_cox(time: pd.Series, event: pd.Series, x: pd.DataFrame, ridge: float = 1e-6) -> pd.DataFrame:
    frame = pd.concat(
        [
            pd.to_numeric(time, errors="coerce").rename("time"),
            pd.to_numeric(event, errors="coerce").rename("event"),
            x,
        ],
        axis=1,
    ).replace([np.inf, -np.inf], np.nan)
    for col in x.columns:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
        frame[col] = frame[col].fillna(frame[col].median())
    frame = frame.dropna(subset=["time", "event"])
    frame = frame[(frame["time"] > 0) & frame["event"].isin([0, 1])]
    names = list(x.columns)
    xmat = frame[names].to_numpy(dtype=float)
    time_arr = frame["time"].to_numpy(dtype=float)
    event_arr = frame["event"].to_numpy(dtype=int)
    order = np.argsort(-time_arr)
    xmat = xmat[order]
    event_arr = event_arr[order]

    def nll_and_grad(beta: np.ndarray) -> tuple[float, np.ndarray]:
        eta = np.clip(xmat @ beta, -50, 50)
        exp_eta = np.exp(eta)
        risk0 = np.cumsum(exp_eta)
        riskx = np.cumsum(exp_eta[:, None] * xmat, axis=0)
        event_mask = event_arr == 1
        loglik = eta[event_mask].sum() - np.log(risk0[event_mask]).sum()
        grad = xmat[event_mask].sum(axis=0) - (riskx[event_mask] / risk0[event_mask, None]).sum(axis=0)
        return -loglik + 0.5 * ridge * float(beta @ beta), -grad + ridge * beta

    result = optimize.minimize(
        lambda b: nll_and_grad(b)[0],
        np.zeros(len(names), dtype=float),
        jac=lambda b: nll_and_grad(b)[1],
        method="BFGS",
        options={"maxiter": 500, "gtol": 1e-6},
    )
    beta = result.x
    hess_inv = np.asarray(result.hess_inv) if hasattr(result, "hess_inv") else np.eye(len(names)) * np.nan
    se = np.sqrt(np.diag(hess_inv))
    z = beta / se
    p = 2 * stats.norm.sf(np.abs(z))
    return pd.DataFrame(
        {
            "term": names,
            "beta": beta,
            "hr": np.exp(beta),
            "ci_low": np.exp(beta - 1.96 * se),
            "ci_high": np.exp(beta + 1.96 * se),
            "se": se,
            "z": z,
            "p": p,
            "n": len(frame),
            "events": int(frame["event"].sum()),
        }
    )


def zscore(series: pd.Series) -> pd.Series:
    return zscore_from_train(pd.to_numeric(series, errors="coerce"))


def clean_for_model(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out[TIME_COL] = pd.to_numeric(out[TIME_COL], errors="coerce")
    out[EVENT_COL] = pd.to_numeric(out[EVENT_COL], errors="coerce")
    out["alps"] = pd.to_numeric(out["alps"], errors="coerce")
    out["alps_L"] = pd.to_numeric(out["alps_L"], errors="coerce")
    out["alps_R"] = pd.to_numeric(out["alps_R"], errors="coerce")
    out["contralateral_alps"] = pd.to_numeric(out["contralateral_alps"], errors="coerce")
    out["ipsilateral_alps"] = pd.to_numeric(out["ipsilateral_alps"], errors="coerce")
    return out


def prepare_scores(df: pd.DataFrame) -> pd.DataFrame:
    out = clean_for_model(df)
    out["clinical_WHO CNS Grade"] = pd.to_numeric(out["clinical_WHO CNS Grade"], errors="coerce")
    out["asl_intensity_z"] = mean_z_score(out, ASL_INTENSITY_FEATURES)
    out["asl_heterogeneity_z"] = mean_z_score(out, ASL_HETEROGENEITY_FEATURES)
    out["low_bilateral_alps_z"] = -zscore(out["alps"])
    out["low_contralateral_alps_z"] = -zscore(out["contralateral_alps"])
    out["low_ipsilateral_alps_z"] = -zscore(out["ipsilateral_alps"])
    out["alps_asymmetry_contra_minus_ipsi"] = out["contralateral_alps"] - out["ipsilateral_alps"]
    out["alps_asymmetry_z"] = zscore(out["alps_asymmetry_contra_minus_ipsi"])
    out["high_asl_heterogeneity"] = (out["asl_heterogeneity_z"] >= out["asl_heterogeneity_z"].median()).astype(int)
    out["low_contralateral_alps_mean_split"] = (
        out["contralateral_alps"] <= out["contralateral_alps"].mean()
    ).astype(int)
    out["low_contralateral_alps_median_split"] = (
        out["contralateral_alps"] <= out["contralateral_alps"].median()
    ).astype(int)
    out["high_asl_low_contra_alps"] = (
        out["high_asl_heterogeneity"].eq(1) & out["low_contralateral_alps_mean_split"].eq(1)
    ).astype(int)
    out["asl_heterogeneity_x_low_contra_mean"] = (
        out["asl_heterogeneity_z"] * out["low_contralateral_alps_mean_split"]
    )
    return out


def base_filters(df: pd.DataFrame) -> dict[str, pd.Series]:
    idhwt_g4 = (
        df["clinical_IDH"].astype(str).str.lower().eq("wildtype")
        & pd.to_numeric(df["clinical_WHO CNS Grade"], errors="coerce").eq(4)
        & df["alps_status"].eq("success")
        & df["contralateral_alps_valid"].astype(bool)
    )
    gtr_str = df["clinical_EOR"].astype(str).str.upper().isin(["GTR", "STR"])
    return {
        "idhwt_g4_all_eor": idhwt_g4,
        "idhwt_g4_gtr_str": idhwt_g4 & gtr_str,
    }


def core_design(df: pd.DataFrame) -> pd.DataFrame:
    return make_core_covariates(df)


def age_eor_design(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out["age_z"] = zscore(df["clinical_Age at MRI"])
    out["eor_str"] = df["clinical_EOR"].astype(str).str.upper().eq("STR").astype(float)
    return out


def run_models_for_cohort(cohort: pd.DataFrame, side_rule: str, cohort_name: str) -> list[pd.DataFrame]:
    rows = []
    if len(cohort) < 30 or int(cohort[EVENT_COL].sum()) < 10:
        return rows

    model_designs = {
        "literature_like_age_eor_low_contralateral_mean_split": pd.concat(
            [age_eor_design(cohort), cohort[["low_contralateral_alps_mean_split"]]], axis=1
        ),
        "literature_like_age_eor_low_contralateral_median_split": pd.concat(
            [age_eor_design(cohort), cohort[["low_contralateral_alps_median_split"]]], axis=1
        ),
        "core_plus_asl_heterogeneity_contralateral_alps": pd.concat(
            [core_design(cohort), cohort[["asl_heterogeneity_z", "low_contralateral_alps_z"]]], axis=1
        ),
        "core_plus_asl_heterogeneity_ipsilateral_alps": pd.concat(
            [core_design(cohort), cohort[["asl_heterogeneity_z", "low_ipsilateral_alps_z"]]], axis=1
        ),
        "core_plus_asl_heterogeneity_bilateral_alps": pd.concat(
            [core_design(cohort), cohort[["asl_heterogeneity_z", "low_bilateral_alps_z"]]], axis=1
        ),
        "core_plus_asl_heterogeneity_contralateral_interaction": pd.concat(
            [
                core_design(cohort),
                cohort[
                    [
                        "asl_heterogeneity_z",
                        "low_contralateral_alps_z",
                        "low_contralateral_alps_mean_split",
                        "asl_heterogeneity_x_low_contra_mean",
                    ]
                ],
            ],
            axis=1,
        ),
        "core_plus_high_asl_low_contralateral_alps": pd.concat(
            [
                core_design(cohort),
                cohort[
                    [
                        "high_asl_heterogeneity",
                        "low_contralateral_alps_mean_split",
                        "high_asl_low_contra_alps",
                    ]
                ],
            ],
            axis=1,
        ),
        "core_plus_asl_heterogeneity_alps_asymmetry": pd.concat(
            [core_design(cohort), cohort[["asl_heterogeneity_z", "alps_asymmetry_z"]]], axis=1
        ),
    }
    for model_name, design in model_designs.items():
        fit = fit_cox(cohort[TIME_COL], cohort[EVENT_COL], design)
        fit.insert(0, "model", model_name)
        fit.insert(0, "cohort", cohort_name)
        fit.insert(0, "side_rule", side_rule)
        rows.append(fit)
    return rows


def describe_asl_alps_groups(cohort: pd.DataFrame, side_rule: str, cohort_name: str) -> pd.DataFrame:
    out = cohort.copy()
    out["asl_contralateral_alps_group"] = np.select(
        [
            out["high_asl_heterogeneity"].eq(1) & out["low_contralateral_alps_mean_split"].eq(1),
            out["high_asl_heterogeneity"].eq(1) & out["low_contralateral_alps_mean_split"].eq(0),
            out["high_asl_heterogeneity"].eq(0) & out["low_contralateral_alps_mean_split"].eq(1),
        ],
        [
            "high_ASL_heterogeneity_low_contralateral_ALPS",
            "high_ASL_heterogeneity_high_contralateral_ALPS",
            "low_ASL_heterogeneity_low_contralateral_ALPS",
        ],
        default="low_ASL_heterogeneity_high_contralateral_ALPS",
    )
    rows = []
    for group, sub in out.groupby("asl_contralateral_alps_group"):
        rows.append(
            {
                "side_rule": side_rule,
                "cohort": cohort_name,
                "group": group,
                "n": len(sub),
                "events": int(pd.to_numeric(sub[EVENT_COL], errors="coerce").eq(1).sum()),
                "median_os_days": float(pd.to_numeric(sub[TIME_COL], errors="coerce").median()),
                "median_asl_heterogeneity_z": float(sub["asl_heterogeneity_z"].median()),
                "median_contralateral_alps": float(sub["contralateral_alps"].median()),
                "median_ipsilateral_alps": float(sub["ipsilateral_alps"].median()),
                "median_bilateral_alps": float(sub["alps"].median()),
            }
        )
    return pd.DataFrame(rows)


def main() -> int:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    columns = pd.read_csv(DATA_PATH, nrows=0).columns.tolist()
    usecols = [
        "sample_id",
        "alps_status",
        "alps",
        "alps_L",
        "alps_R",
        "clinical_IDH",
        "clinical_WHO CNS Grade",
        "clinical_Final pathologic diagnosis (WHO 2021)",
        "clinical_Sex",
        "clinical_Age at MRI",
        "clinical_MGMT status",
        "clinical_EOR",
        TIME_COL,
        EVENT_COL,
        "tumor_aware_tumor_segmentation",
        "tumor_aware_left_scr_proj_center_ijk",
        "tumor_aware_left_slf_assoc_center_ijk",
        "tumor_aware_right_scr_proj_center_ijk",
        "tumor_aware_right_slf_assoc_center_ijk",
        "tumor_aware_left_scr_proj_direct_overlap_voxels",
        "tumor_aware_left_scr_proj_margin_overlap_voxels",
        "tumor_aware_left_slf_assoc_direct_overlap_voxels",
        "tumor_aware_left_slf_assoc_margin_overlap_voxels",
        "tumor_aware_right_scr_proj_direct_overlap_voxels",
        "tumor_aware_right_scr_proj_margin_overlap_voxels",
        "tumor_aware_right_slf_assoc_direct_overlap_voxels",
        "tumor_aware_right_slf_assoc_margin_overlap_voxels",
    ]
    usecols += [feature for feature in ASL_INTENSITY_FEATURES + ASL_HETEROGENEITY_FEATURES if feature in columns]
    df = pd.read_csv(DATA_PATH, usecols=[col for col in usecols if col in columns], low_memory=False)

    laterality = pd.DataFrame([tumor_laterality_from_segmentation(row) for _, row in df.iterrows()])
    df = df.merge(laterality, on="sample_id", how="left", validate="one_to_one")

    rule_specs = {
        "strict80_marginclean": ("tumor_side_strict80", True),
        "majority60_marginclean": ("tumor_side_majority60", True),
        "majority_any_overlap": ("tumor_side_majority", False),
    }
    all_patient_scores = []
    cox_tables = []
    group_tables = []
    cohort_count_rows = []

    for rule_name, (side_col, require_margin_clean) in rule_specs.items():
        scored = assign_lateralized_alps(df, side_col=side_col, require_margin_clean=require_margin_clean)
        scored["side_rule"] = rule_name
        scored = prepare_scores(scored)
        all_patient_scores.append(scored)
        filters = base_filters(scored)
        for cohort_name, mask in filters.items():
            cohort = scored.loc[mask].copy()
            cohort_count_rows.append(
                {
                    "side_rule": rule_name,
                    "cohort": cohort_name,
                    "n": int(len(cohort)),
                    "events": int(pd.to_numeric(cohort[EVENT_COL], errors="coerce").eq(1).sum()),
                    "median_os_days": float(pd.to_numeric(cohort[TIME_COL], errors="coerce").median())
                    if len(cohort)
                    else np.nan,
                    "mean_contralateral_alps": float(cohort["contralateral_alps"].mean()) if len(cohort) else np.nan,
                    "median_contralateral_alps": float(cohort["contralateral_alps"].median()) if len(cohort) else np.nan,
                }
            )
            cox_tables.extend(run_models_for_cohort(cohort, rule_name, cohort_name))
            if len(cohort):
                group_tables.append(describe_asl_alps_groups(cohort, rule_name, cohort_name))

    patient_scores = pd.concat(all_patient_scores, ignore_index=True)
    patient_cols = [
        "side_rule",
        "sample_id",
        "clinical_IDH",
        "clinical_WHO CNS Grade",
        "clinical_Age at MRI",
        "clinical_Sex",
        "clinical_MGMT status",
        "clinical_EOR",
        TIME_COL,
        EVENT_COL,
        "alps",
        "alps_L",
        "alps_R",
        "contralateral_alps",
        "ipsilateral_alps",
        "contralateral_alps_side",
        "ipsilateral_alps_side",
        "contralateral_alps_valid",
        "contralateral_alps_issue",
        "tumor_side_strict80",
        "tumor_side_majority60",
        "tumor_side_majority",
        "tumor_left_fraction",
        "tumor_right_fraction",
        "tumor_centroid_x",
        "tumor_min_x",
        "tumor_max_x",
        "tumor_midline_x",
        "tumor_crosses_midline",
        "asl_heterogeneity_z",
        "asl_intensity_z",
        "low_contralateral_alps_z",
        "low_ipsilateral_alps_z",
        "low_bilateral_alps_z",
        "alps_asymmetry_contra_minus_ipsi",
        "high_asl_heterogeneity",
        "low_contralateral_alps_mean_split",
        "low_contralateral_alps_median_split",
        "high_asl_low_contra_alps",
    ]
    patient_scores[patient_cols].to_csv(OUTDIR / "contralateral_alps_patient_scores.csv", index=False)

    cox_results = pd.concat(cox_tables, ignore_index=True) if cox_tables else pd.DataFrame()
    cox_results.to_csv(OUTDIR / "contralateral_alps_cox_results.csv", index=False)
    group_desc = pd.concat(group_tables, ignore_index=True) if group_tables else pd.DataFrame()
    group_desc.to_csv(OUTDIR / "contralateral_asl_alps_group_descriptives.csv", index=False)
    cohort_counts = pd.DataFrame(cohort_count_rows)
    cohort_counts.to_csv(OUTDIR / "contralateral_alps_cohort_counts.csv", index=False)

    terms_of_interest = [
        "low_contralateral_alps_mean_split",
        "low_contralateral_alps_median_split",
        "low_contralateral_alps_z",
        "low_ipsilateral_alps_z",
        "low_bilateral_alps_z",
        "asl_heterogeneity_z",
        "asl_heterogeneity_x_low_contra_mean",
        "high_asl_low_contra_alps",
        "alps_asymmetry_z",
    ]
    key_results = (
        cox_results[cox_results["term"].isin(terms_of_interest)]
        .sort_values(["side_rule", "cohort", "model", "term"])
        .copy()
    )
    key_results.to_csv(OUTDIR / "contralateral_alps_key_results.csv", index=False)

    summary = {
        "analysis": "Tumor-laterality-aware contralateral DTI-ALPS using FSL/gbarisano left/right ALPS values.",
        "side_rules": {
            "strict80_marginclean": "Tumor side required at least 80% of tumor voxels on one side, and contralateral ALPS ROIs had no direct or 5 mm safety-margin tumor overlap.",
            "majority60_marginclean": "Tumor side required at least 60% of tumor voxels on one side, and contralateral ALPS ROIs had no direct or 5 mm safety-margin tumor overlap.",
            "majority_any_overlap": "Tumor side assigned by majority tumor voxels; contralateral ROI overlap was not used as an exclusion.",
        },
        "cohort_counts": cohort_counts.to_dict(orient="records"),
        "key_results": key_results.to_dict(orient="records"),
        "outputs": {
            "patient_scores": str(OUTDIR / "contralateral_alps_patient_scores.csv"),
            "cohort_counts": str(OUTDIR / "contralateral_alps_cohort_counts.csv"),
            "cox_results": str(OUTDIR / "contralateral_alps_cox_results.csv"),
            "key_results": str(OUTDIR / "contralateral_alps_key_results.csv"),
            "group_descriptives": str(OUTDIR / "contralateral_asl_alps_group_descriptives.csv"),
        },
    }
    (OUTDIR / "contralateral_alps_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
