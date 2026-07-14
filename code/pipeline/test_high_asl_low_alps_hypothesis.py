from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats


WORKDIR = Path(os.environ.get("UCSF_PROJECT_ROOT", str(Path(__file__).resolve().parents[2])))
DATA_PATH = Path(
    os.environ.get(
        "UCSF_STUDY_DATA_PATH",
        str(WORKDIR / "radiomics_outputs" / "study_tables" / "ucsf_full_study_radiomics_clinical_alps.csv.gz"),
    )
)
OUTDIR = Path(
    os.environ.get(
        "UCSF_HYPOTHESIS_OUTDIR",
        str(WORKDIR / "radiomics_outputs" / "study_tables" / "high_asl_low_alps_hypothesis"),
    )
)

TIME_COL = "clinical_OS"
EVENT_COL = "clinical_1-dead 0-alive"

ASL_INTENSITY_FEATURES = [
    "asl__original_firstorder_Mean",
    "asl__original_firstorder_Median",
    "asl__original_firstorder_90Percentile",
    "asl__original_firstorder_Maximum",
    "asl__original_firstorder_RootMeanSquared",
]

ASL_HETEROGENEITY_FEATURES = [
    "asl__original_glszm_ZoneEntropy",
    "asl__log-sigma-1-0-mm-3D_glszm_ZoneEntropy",
    "asl__log-sigma-2-0-mm-3D_glszm_ZoneEntropy",
    "asl__log-sigma-3-0-mm-3D_glszm_ZoneEntropy",
    "asl__wavelet-LHL_glszm_ZoneEntropy",
    "asl__wavelet-LLH_glszm_ZoneEntropy",
    "asl__log-sigma-1-0-mm-3D_glszm_GrayLevelNonUniformity",
    "asl__log-sigma-2-0-mm-3D_glszm_GrayLevelNonUniformity",
    "asl__log-sigma-3-0-mm-3D_glszm_GrayLevelNonUniformity",
    "asl__wavelet-LHL_glszm_GrayLevelNonUniformity",
]


def zscore_from_train(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    med = values.median()
    filled = values.fillna(med)
    sd = filled.std(ddof=0)
    if not np.isfinite(sd) or sd == 0:
        return filled * 0
    return (filled - filled.mean()) / sd


def mean_z_score(df: pd.DataFrame, features: list[str]) -> pd.Series:
    available = [feature for feature in features if feature in df.columns]
    z = pd.DataFrame({feature: zscore_from_train(df[feature]) for feature in available}, index=df.index)
    return z.mean(axis=1)


def make_core_covariates(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    age = pd.to_numeric(df["clinical_Age at MRI"], errors="coerce")
    out["age_z"] = zscore_from_train(age)
    out["sex_male"] = df["clinical_Sex"].astype(str).str.upper().eq("M").astype(float)
    mgmt = df["clinical_MGMT status"].astype(str).str.lower()
    out["mgmt_positive"] = mgmt.eq("positive").astype(float)
    out["mgmt_unknown_or_indeterminate"] = (~mgmt.isin(["positive", "negative"])).astype(float)
    out["eor_gtr"] = df["clinical_EOR"].astype(str).str.upper().eq("GTR").astype(float)
    return out


def cox_fit(time: pd.Series, event: pd.Series, x: pd.DataFrame, ridge: float = 1e-6) -> pd.DataFrame:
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
    means = xmat.mean(axis=0)
    stds = xmat.std(axis=0)
    stds = np.where(stds > 1e-8, stds, 1.0)
    xmat = (xmat - means) / stds
    time_arr = frame["time"].to_numpy(dtype=float)
    event_arr = frame["event"].to_numpy(dtype=int)

    order = np.argsort(-time_arr)
    xmat = xmat[order]
    event_arr = event_arr[order]

    def nll_grad_hess(beta: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
        eta = np.clip(xmat @ beta, -50, 50)
        exp_eta = np.exp(eta)
        risk0 = np.cumsum(exp_eta)
        riskx = np.cumsum(exp_eta[:, None] * xmat, axis=0)
        event_mask = event_arr == 1
        loglik = eta[event_mask].sum() - np.log(risk0[event_mask]).sum()
        grad = xmat[event_mask].sum(axis=0) - (riskx[event_mask] / risk0[event_mask, None]).sum(axis=0)
        nll = -loglik + 0.5 * ridge * float(beta @ beta)
        ngrad = -grad + ridge * beta
        return nll, ngrad, np.empty((len(beta), len(beta)))

    result = optimize.minimize(
        lambda b: nll_grad_hess(b)[0],
        np.zeros(len(names)),
        jac=lambda b: nll_grad_hess(b)[1],
        method="BFGS",
        options={"maxiter": 500, "gtol": 1e-6},
    )
    beta = result.x
    hess_inv = result.hess_inv if hasattr(result, "hess_inv") else np.eye(len(names)) * np.nan
    se = np.sqrt(np.diag(np.asarray(hess_inv)))
    z = beta / se
    p = 2 * stats.norm.sf(np.abs(z))
    return pd.DataFrame(
        {
            "term": names,
            "beta_per_sd": beta,
            "hr_per_sd": np.exp(beta),
            "se": se,
            "z": z,
            "p": p,
            "n": len(frame),
            "events": int(frame["event"].sum()),
        }
    )


def describe_groups(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for group, sub in df.groupby("asl_alps_group"):
        rows.append(
            {
                "group": group,
                "n": len(sub),
                "events": int(pd.to_numeric(sub[EVENT_COL], errors="coerce").eq(1).sum()),
                "median_os_days": float(pd.to_numeric(sub[TIME_COL], errors="coerce").median()),
                "median_alps": float(pd.to_numeric(sub["alps"], errors="coerce").median()),
                "median_asl_intensity_score": float(sub["asl_intensity_z"].median()),
                "median_asl_heterogeneity_score": float(sub["asl_heterogeneity_z"].median()),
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
        "clinical_IDH",
        "clinical_WHO CNS Grade",
        "clinical_Final pathologic diagnosis (WHO 2021)",
        "clinical_Sex",
        "clinical_Age at MRI",
        "clinical_MGMT status",
        "clinical_EOR",
        TIME_COL,
        EVENT_COL,
    ]
    usecols += [feature for feature in ASL_INTENSITY_FEATURES + ASL_HETEROGENEITY_FEATURES if feature in columns]
    df = pd.read_csv(DATA_PATH, usecols=usecols, low_memory=False)
    df["clinical_WHO CNS Grade"] = pd.to_numeric(df["clinical_WHO CNS Grade"], errors="coerce")
    df[TIME_COL] = pd.to_numeric(df[TIME_COL], errors="coerce")
    df[EVENT_COL] = pd.to_numeric(df[EVENT_COL], errors="coerce")
    df["alps"] = pd.to_numeric(df["alps"], errors="coerce")

    idhwt_gbm = df["clinical_IDH"].astype(str).str.lower().eq("wildtype") & df["clinical_WHO CNS Grade"].eq(4)
    alps_valid = df["alps_status"].eq("success") & df["alps"].notna()
    cohort = df.loc[idhwt_gbm & alps_valid].copy()

    cohort["asl_intensity_z"] = mean_z_score(cohort, ASL_INTENSITY_FEATURES)
    cohort["asl_heterogeneity_z"] = mean_z_score(cohort, ASL_HETEROGENEITY_FEATURES)
    cohort["low_alps_z"] = -zscore_from_train(cohort["alps"])
    cohort["high_asl_intensity"] = (cohort["asl_intensity_z"] >= cohort["asl_intensity_z"].median()).astype(int)
    cohort["high_asl_heterogeneity"] = (cohort["asl_heterogeneity_z"] >= cohort["asl_heterogeneity_z"].median()).astype(int)
    cohort["low_alps"] = (cohort["alps"] <= cohort["alps"].median()).astype(int)
    cohort["worst_intensity_low_alps"] = (cohort["high_asl_intensity"].eq(1) & cohort["low_alps"].eq(1)).astype(int)
    cohort["worst_heterogeneity_low_alps"] = (cohort["high_asl_heterogeneity"].eq(1) & cohort["low_alps"].eq(1)).astype(int)
    cohort["asl_alps_group"] = np.select(
        [
            cohort["high_asl_heterogeneity"].eq(1) & cohort["low_alps"].eq(1),
            cohort["high_asl_heterogeneity"].eq(1) & cohort["low_alps"].eq(0),
            cohort["high_asl_heterogeneity"].eq(0) & cohort["low_alps"].eq(1),
        ],
        [
            "high_ASL_heterogeneity_low_ALPS",
            "high_ASL_heterogeneity_high_ALPS",
            "low_ASL_heterogeneity_low_ALPS",
        ],
        default="low_ASL_heterogeneity_high_ALPS",
    )

    core = make_core_covariates(cohort)
    models = {
        "core_plus_continuous_intensity_low_alps": pd.concat(
            [core, cohort[["asl_intensity_z", "low_alps_z"]]], axis=1
        ),
        "core_plus_continuous_heterogeneity_low_alps": pd.concat(
            [core, cohort[["asl_heterogeneity_z", "low_alps_z"]]], axis=1
        ),
        "core_plus_intensity_low_alps_interaction": pd.concat(
            [
                core,
                cohort[["asl_intensity_z", "low_alps_z"]].assign(
                    intensity_x_low_alps=cohort["asl_intensity_z"] * cohort["low_alps_z"]
                ),
            ],
            axis=1,
        ),
        "core_plus_heterogeneity_low_alps_interaction": pd.concat(
            [
                core,
                cohort[["asl_heterogeneity_z", "low_alps_z"]].assign(
                    heterogeneity_x_low_alps=cohort["asl_heterogeneity_z"] * cohort["low_alps_z"]
                ),
            ],
            axis=1,
        ),
        "core_plus_binary_high_intensity_low_alps": pd.concat(
            [core, cohort[["high_asl_intensity", "low_alps", "worst_intensity_low_alps"]]], axis=1
        ),
        "core_plus_binary_high_heterogeneity_low_alps": pd.concat(
            [core, cohort[["high_asl_heterogeneity", "low_alps", "worst_heterogeneity_low_alps"]]], axis=1
        ),
    }

    all_results = []
    for model_name, design in models.items():
        result = cox_fit(cohort[TIME_COL], cohort[EVENT_COL], design)
        result.insert(0, "model", model_name)
        all_results.append(result)
    results = pd.concat(all_results, ignore_index=True)
    results.to_csv(OUTDIR / "core_adjusted_cox_high_asl_low_alps.csv", index=False)

    group_desc = describe_groups(cohort)
    group_desc.to_csv(OUTDIR / "high_asl_low_alps_group_descriptives.csv", index=False)
    cohort[
        [
            "sample_id",
            TIME_COL,
            EVENT_COL,
            "clinical_Age at MRI",
            "clinical_Sex",
            "clinical_MGMT status",
            "clinical_EOR",
            "alps",
            "asl_intensity_z",
            "asl_heterogeneity_z",
            "low_alps_z",
            "high_asl_intensity",
            "high_asl_heterogeneity",
            "low_alps",
            "worst_intensity_low_alps",
            "worst_heterogeneity_low_alps",
            "asl_alps_group",
        ]
    ].to_csv(OUTDIR / "hypothesis_patient_scores.csv", index=False)

    summary_terms = [
        "asl_intensity_z",
        "asl_heterogeneity_z",
        "low_alps_z",
        "intensity_x_low_alps",
        "heterogeneity_x_low_alps",
        "worst_intensity_low_alps",
        "worst_heterogeneity_low_alps",
    ]
    hypothesis_results = results[results["term"].isin(summary_terms)].copy()
    summary = {
        "hypothesis": "High ASL and low DTI-ALPS predict worse survival in IDH-wildtype WHO grade 4 glioblastoma.",
        "adjustment": "Core only: age, sex, MGMT status, and EOR. No tumor-volume or shape adjustment.",
        "cohort": {
            "name": "IDH-wildtype WHO grade 4 with valid Python DTI-ALPS",
            "n": int(len(cohort)),
            "events": int(cohort[EVENT_COL].eq(1).sum()),
            "median_os_days": float(cohort[TIME_COL].median()),
        },
        "asl_intensity_features": [f for f in ASL_INTENSITY_FEATURES if f in cohort.columns],
        "asl_heterogeneity_features": [f for f in ASL_HETEROGENEITY_FEATURES if f in cohort.columns],
        "hypothesis_terms": hypothesis_results.to_dict(orient="records"),
        "group_descriptives": group_desc.to_dict(orient="records"),
        "outputs": {
            "cox_results": str(OUTDIR / "core_adjusted_cox_high_asl_low_alps.csv"),
            "group_descriptives": str(OUTDIR / "high_asl_low_alps_group_descriptives.csv"),
            "patient_scores": str(OUTDIR / "hypothesis_patient_scores.csv"),
        },
    }
    (OUTDIR / "high_asl_low_alps_hypothesis_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
