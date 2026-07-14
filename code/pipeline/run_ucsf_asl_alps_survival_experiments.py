from __future__ import annotations

import json
import math
import os
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize, stats
from sklearn.model_selection import StratifiedKFold


WORKDIR = Path(os.environ.get("UCSF_PROJECT_ROOT", str(Path(__file__).resolve().parents[2])))
DATA_PATH = WORKDIR / "radiomics_outputs" / "study_tables" / "ucsf_full_study_radiomics_clinical_alps.csv.gz"
DATA_PATH = Path(os.environ.get("UCSF_STUDY_DATA_PATH", str(DATA_PATH)))
OUTDIR = Path(
    os.environ.get(
        "UCSF_SURVIVAL_OUTDIR",
        str(WORKDIR / "radiomics_outputs" / "study_tables" / "survival_experiments"),
    )
)

ID_COL = "sample_id"
TIME_COL = "clinical_OS"
EVENT_COL = "clinical_1-dead 0-alive"

CLINICAL_COLS = [
    "sample_id",
    "alps_status",
    "alps",
    "alps_L",
    "alps_R",
    "clinical_Sex",
    "clinical_Age at MRI",
    "clinical_WHO CNS Grade",
    "clinical_Final pathologic diagnosis (WHO 2021)",
    "clinical_MGMT status",
    "clinical_IDH",
    "clinical_1-dead 0-alive",
    "clinical_OS",
    "clinical_EOR",
    "asl__original_shape_MeshVolume",
    "asl__original_shape_Sphericity",
]


@dataclass
class MatrixSpec:
    names: list[str]
    medians: np.ndarray
    means: np.ndarray
    stds: np.ndarray


def bh_qvalues(pvalues: pd.Series) -> pd.Series:
    p = pd.to_numeric(pvalues, errors="coerce").to_numpy(dtype=float)
    q = np.full_like(p, np.nan)
    valid = np.isfinite(p)
    if not valid.any():
        return pd.Series(q, index=pvalues.index)
    pv = p[valid]
    order = np.argsort(pv)
    ranked = pv[order]
    m = len(ranked)
    adjusted = ranked * m / np.arange(1, m + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0, 1)
    out = np.empty_like(pv)
    out[order] = adjusted
    q[valid] = out
    return pd.Series(q, index=pvalues.index)


def feature_parts(feature: str) -> dict[str, str]:
    raw = feature.removeprefix("asl__")
    parts = raw.split("_")
    return {
        "image_type": parts[0] if parts else "",
        "feature_class": parts[-2] if len(parts) >= 2 else "",
        "feature_name": parts[-1] if parts else "",
    }


def make_clinical_features(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out["age_at_mri"] = pd.to_numeric(df["clinical_Age at MRI"], errors="coerce")
    out["sex_male"] = df["clinical_Sex"].astype(str).str.upper().eq("M").astype(float)
    mgmt = df["clinical_MGMT status"].astype(str).str.lower()
    out["mgmt_positive"] = mgmt.eq("positive").astype(float)
    out["mgmt_unknown_or_indeterminate"] = (~mgmt.isin(["positive", "negative"])).astype(float)
    out["eor_gtr"] = df["clinical_EOR"].astype(str).str.upper().eq("GTR").astype(float)
    volume = pd.to_numeric(df["asl__original_shape_MeshVolume"], errors="coerce")
    out["log_tumor_volume"] = np.log1p(volume)
    out["tumor_sphericity"] = pd.to_numeric(df["asl__original_shape_Sphericity"], errors="coerce")
    return out


def fit_matrix_spec(x: pd.DataFrame, names: list[str]) -> MatrixSpec:
    mat = x[names].replace([np.inf, -np.inf], np.nan).to_numpy(dtype=float)
    medians = np.nanmedian(mat, axis=0)
    medians = np.where(np.isfinite(medians), medians, 0.0)
    mat = np.where(np.isfinite(mat), mat, medians)
    means = np.nanmean(mat, axis=0)
    stds = np.nanstd(mat, axis=0)
    stds = np.where((np.isfinite(stds)) & (stds > 1e-8), stds, 1.0)
    return MatrixSpec(names=names, medians=medians, means=means, stds=stds)


def transform_matrix(x: pd.DataFrame, spec: MatrixSpec) -> np.ndarray:
    mat = x[spec.names].replace([np.inf, -np.inf], np.nan).to_numpy(dtype=float)
    mat = np.where(np.isfinite(mat), mat, spec.medians)
    return (mat - spec.means) / spec.stds


def prepare_asl_train_test(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    asl_cols: list[str],
    time_train: np.ndarray,
    event_train: np.ndarray,
    max_features: int,
    corr_threshold: float = 0.90,
    candidate_pool: int = 80,
) -> tuple[np.ndarray, np.ndarray, list[str], pd.DataFrame]:
    raw_train = train_df[asl_cols].replace([np.inf, -np.inf], np.nan).to_numpy(dtype=float)
    raw_test = test_df[asl_cols].replace([np.inf, -np.inf], np.nan).to_numpy(dtype=float)

    med = np.nanmedian(raw_train, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    train = np.where(np.isfinite(raw_train), raw_train, med)
    test = np.where(np.isfinite(raw_test), raw_test, med)
    mean = np.nanmean(train, axis=0)
    sd = np.nanstd(train, axis=0)
    keep = np.isfinite(sd) & (sd > 1e-8)
    kept_cols = [col for col, ok in zip(asl_cols, keep) if ok]
    train = (train[:, keep] - mean[keep]) / sd[keep]
    test = (test[:, keep] - mean[keep]) / sd[keep]

    score = cox_score_test_matrix(time_train, event_train, train)
    score["feature"] = kept_cols
    score = score.sort_values(["p", "abs_z"], ascending=[True, False]).reset_index(drop=True)
    candidates = score.head(min(candidate_pool, len(score)))

    selected_indices: list[int] = []
    selected_features: list[str] = []
    feature_to_index = {feature: idx for idx, feature in enumerate(kept_cols)}
    for feature in candidates["feature"]:
        idx = feature_to_index[feature]
        if not selected_indices:
            selected_indices.append(idx)
            selected_features.append(feature)
        else:
            corr = np.corrcoef(train[:, selected_indices].T, train[:, idx])[-1, :-1]
            if np.nanmax(np.abs(corr)) < corr_threshold:
                selected_indices.append(idx)
                selected_features.append(feature)
        if len(selected_features) >= max_features:
            break

    if not selected_indices:
        return np.empty((len(train_df), 0)), np.empty((len(test_df), 0)), [], score
    return train[:, selected_indices], test[:, selected_indices], selected_features, score


def cox_score_test_matrix(time: np.ndarray, event: np.ndarray, x: np.ndarray) -> pd.DataFrame:
    valid = np.isfinite(time) & np.isfinite(event)
    time = time[valid].astype(float)
    event = event[valid].astype(int)
    x = x[valid]

    order = np.argsort(-time)
    x = x[order]
    event = event[order]
    risk_count = np.arange(1, len(time) + 1, dtype=float)
    cum_x = np.cumsum(x, axis=0)
    cum_x2 = np.cumsum(x * x, axis=0)
    event_mask = event == 1
    if not event_mask.any():
        return pd.DataFrame({"z": np.zeros(x.shape[1]), "p": np.ones(x.shape[1]), "abs_z": np.zeros(x.shape[1])})

    ex = cum_x[event_mask] / risk_count[event_mask, None]
    ex2 = cum_x2[event_mask] / risk_count[event_mask, None]
    u = x[event_mask].sum(axis=0) - ex.sum(axis=0)
    info = (ex2 - ex * ex).sum(axis=0)
    z = np.divide(u, np.sqrt(info), out=np.zeros_like(u), where=info > 1e-12)
    p = 2 * stats.norm.sf(np.abs(z))
    return pd.DataFrame({"z": z, "p": p, "abs_z": np.abs(z)})


def fit_cox_ridge(
    x: np.ndarray,
    time: np.ndarray,
    event: np.ndarray,
    alpha: float = 1.0,
) -> np.ndarray:
    valid = np.isfinite(time) & np.isfinite(event) & np.isfinite(x).all(axis=1)
    x = x[valid].astype(float)
    time = time[valid].astype(float)
    event = event[valid].astype(int)
    if x.shape[1] == 0:
        return np.zeros(0)

    order = np.argsort(-time)
    x = x[order]
    event = event[order]

    def nll_grad(beta: np.ndarray) -> tuple[float, np.ndarray]:
        eta = np.clip(x @ beta, -50, 50)
        exp_eta = np.exp(eta)
        risk0 = np.cumsum(exp_eta)
        riskx = np.cumsum(exp_eta[:, None] * x, axis=0)
        event_mask = event == 1
        loglik = eta[event_mask].sum() - np.log(risk0[event_mask]).sum()
        grad = x[event_mask].sum(axis=0) - (riskx[event_mask] / risk0[event_mask, None]).sum(axis=0)
        nll = -loglik + 0.5 * alpha * float(beta @ beta)
        ngrad = -grad + alpha * beta
        return nll, ngrad

    result = optimize.minimize(
        lambda beta: nll_grad(beta)[0],
        x0=np.zeros(x.shape[1]),
        jac=lambda beta: nll_grad(beta)[1],
        method="BFGS",
        options={"gtol": 1e-5, "maxiter": 300},
    )
    return result.x.astype(float)


def harrell_c_index(time: np.ndarray, event: np.ndarray, risk: np.ndarray) -> float:
    valid = np.isfinite(time) & np.isfinite(event) & np.isfinite(risk)
    time = time[valid]
    event = event[valid].astype(int)
    risk = risk[valid]
    concordant = 0.0
    comparable = 0.0
    n = len(time)
    for i in range(n):
        if event[i] != 1:
            continue
        mask = time > time[i]
        if not mask.any():
            continue
        comparable += float(mask.sum())
        concordant += float((risk[i] > risk[mask]).sum())
        concordant += 0.5 * float((risk[i] == risk[mask]).sum())
    return float(concordant / comparable) if comparable else np.nan


def build_model_matrices(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    model: str,
    asl_cols: list[str],
    time_train: np.ndarray,
    event_train: np.ndarray,
    max_asl_features: int,
) -> tuple[np.ndarray, np.ndarray, list[str], pd.DataFrame | None]:
    clinical_train = make_clinical_features(train_df)
    clinical_test = make_clinical_features(test_df)
    base_names = list(clinical_train.columns)
    spec = fit_matrix_spec(clinical_train, base_names)
    x_train_parts = [transform_matrix(clinical_train, spec)]
    x_test_parts = [transform_matrix(clinical_test, spec)]
    names = [f"clinical_volume::{name}" for name in base_names]
    selection_scores = None

    if "alps" in model:
        alps_train = pd.DataFrame({"alps": pd.to_numeric(train_df["alps"], errors="coerce")}, index=train_df.index)
        alps_test = pd.DataFrame({"alps": pd.to_numeric(test_df["alps"], errors="coerce")}, index=test_df.index)
        alps_spec = fit_matrix_spec(alps_train, ["alps"])
        x_train_parts.append(transform_matrix(alps_train, alps_spec))
        x_test_parts.append(transform_matrix(alps_test, alps_spec))
        names.append("alps::alps")

    if "asl" in model:
        asl_train, asl_test, selected, selection_scores = prepare_asl_train_test(
            train_df,
            test_df,
            asl_cols,
            time_train,
            event_train,
            max_features=max_asl_features,
        )
        x_train_parts.append(asl_train)
        x_test_parts.append(asl_test)
        names.extend([f"asl::{feature}" for feature in selected])

    return np.column_stack(x_train_parts), np.column_stack(x_test_parts), names, selection_scores


def run_experiment(
    df: pd.DataFrame,
    cohort_name: str,
    cohort_mask: pd.Series,
    models: list[str],
    asl_cols: list[str],
    n_repeats: int = 20,
    n_splits: int = 5,
    alpha: float = 1.0,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cohort = df.loc[cohort_mask].copy()
    cohort = cohort[
        pd.to_numeric(cohort[TIME_COL], errors="coerce").notna()
        & pd.to_numeric(cohort[EVENT_COL], errors="coerce").isin([0, 1])
    ].copy()
    cohort[TIME_COL] = pd.to_numeric(cohort[TIME_COL], errors="coerce")
    cohort[EVENT_COL] = pd.to_numeric(cohort[EVENT_COL], errors="coerce").astype(int)
    max_asl = 12 if len(cohort) >= 200 else 8

    fold_rows = []
    prediction_rows = []
    selected_counter: dict[str, Counter[str]] = defaultdict(Counter)
    coef_rows = []

    for repeat in range(n_repeats):
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=20260506 + repeat)
        y_strat = cohort[EVENT_COL].to_numpy()
        for fold, (train_idx, test_idx) in enumerate(splitter.split(cohort, y_strat), start=1):
            train_df = cohort.iloc[train_idx].copy()
            test_df = cohort.iloc[test_idx].copy()
            time_train = train_df[TIME_COL].to_numpy(dtype=float)
            event_train = train_df[EVENT_COL].to_numpy(dtype=int)
            time_test = test_df[TIME_COL].to_numpy(dtype=float)
            event_test = test_df[EVENT_COL].to_numpy(dtype=int)

            for model in models:
                x_train, x_test, names, _ = build_model_matrices(
                    train_df,
                    test_df,
                    model,
                    asl_cols,
                    time_train,
                    event_train,
                    max_asl_features=max_asl,
                )
                beta = fit_cox_ridge(x_train, time_train, event_train, alpha=alpha)
                risk_test = x_test @ beta
                cindex = harrell_c_index(time_test, event_test, risk_test)
                fold_rows.append(
                    {
                        "cohort": cohort_name,
                        "model": model,
                        "repeat": repeat + 1,
                        "fold": fold,
                        "n_train": int(len(train_df)),
                        "n_test": int(len(test_df)),
                        "events_train": int(event_train.sum()),
                        "events_test": int(event_test.sum()),
                        "n_features": int(len(names)),
                        "c_index": cindex,
                    }
                )
                for name, coeff in zip(names, beta):
                    coef_rows.append(
                        {
                            "cohort": cohort_name,
                            "model": model,
                            "repeat": repeat + 1,
                            "fold": fold,
                            "feature": name,
                            "coef": float(coeff),
                        }
                    )
                    if name.startswith("asl::"):
                        selected_counter[f"{cohort_name}::{model}"][name.removeprefix("asl::")] += 1
                for sample_id, time, event, risk in zip(test_df[ID_COL], time_test, event_test, risk_test):
                    prediction_rows.append(
                        {
                            "cohort": cohort_name,
                            "model": model,
                            "repeat": repeat + 1,
                            "fold": fold,
                            "sample_id": sample_id,
                            "time": float(time),
                            "event": int(event),
                            "risk_score": float(risk),
                        }
                    )

    selected_rows = []
    possible = n_repeats * n_splits
    for key, counter in selected_counter.items():
        cohort_key, model_key = key.split("::", 1)
        for feature, count in counter.most_common():
            row = {
                "cohort": cohort_key,
                "model": model_key,
                "feature": feature,
                "selected_folds": int(count),
                "selected_fraction": float(count / possible),
            }
            row.update(feature_parts(feature))
            selected_rows.append(row)

    return pd.DataFrame(fold_rows), pd.DataFrame(prediction_rows), pd.DataFrame(selected_rows), pd.DataFrame(coef_rows)


def aggregate_performance(folds: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    per_repeat = []
    for (cohort, model, repeat), sub in predictions.groupby(["cohort", "model", "repeat"]):
        per_repeat.append(
            {
                "cohort": cohort,
                "model": model,
                "repeat": repeat,
                "repeat_c_index": harrell_c_index(
                    sub["time"].to_numpy(dtype=float),
                    sub["event"].to_numpy(dtype=int),
                    sub["risk_score"].to_numpy(dtype=float),
                ),
            }
        )
    repeat_df = pd.DataFrame(per_repeat)
    summary = (
        repeat_df.groupby(["cohort", "model"])
        .agg(
            mean_repeat_c_index=("repeat_c_index", "mean"),
            sd_repeat_c_index=("repeat_c_index", "std"),
            median_repeat_c_index=("repeat_c_index", "median"),
            min_repeat_c_index=("repeat_c_index", "min"),
            max_repeat_c_index=("repeat_c_index", "max"),
            repeats=("repeat_c_index", "count"),
        )
        .reset_index()
    )
    fold_summary = (
        folds.groupby(["cohort", "model"])
        .agg(
            mean_fold_c_index=("c_index", "mean"),
            sd_fold_c_index=("c_index", "std"),
            median_n_features=("n_features", "median"),
            n_folds=("c_index", "count"),
            n_train_median=("n_train", "median"),
            n_test_median=("n_test", "median"),
            events_test_median=("events_test", "median"),
        )
        .reset_index()
    )
    return summary.merge(fold_summary, on=["cohort", "model"], how="left")


def paired_model_deltas(predictions: pd.DataFrame, baseline_model: str) -> pd.DataFrame:
    rows = []
    for cohort, cohort_df in predictions.groupby("cohort"):
        models = sorted(cohort_df["model"].unique())
        for model in models:
            if model == baseline_model:
                continue
            for repeat in sorted(cohort_df["repeat"].unique()):
                base = cohort_df[(cohort_df["model"].eq(baseline_model)) & (cohort_df["repeat"].eq(repeat))]
                comp = cohort_df[(cohort_df["model"].eq(model)) & (cohort_df["repeat"].eq(repeat))]
                if base.empty or comp.empty:
                    continue
                base_c = harrell_c_index(base["time"].to_numpy(float), base["event"].to_numpy(int), base["risk_score"].to_numpy(float))
                comp_c = harrell_c_index(comp["time"].to_numpy(float), comp["event"].to_numpy(int), comp["risk_score"].to_numpy(float))
                rows.append(
                    {
                        "cohort": cohort,
                        "baseline_model": baseline_model,
                        "comparison_model": model,
                        "repeat": repeat,
                        "baseline_c_index": base_c,
                        "comparison_c_index": comp_c,
                        "delta_c_index": comp_c - base_c,
                    }
                )
    deltas = pd.DataFrame(rows)
    if deltas.empty:
        return deltas
    p_rows = []
    for keys, sub in deltas.groupby(["cohort", "baseline_model", "comparison_model"]):
        stat = stats.ttest_1samp(sub["delta_c_index"], popmean=0.0, nan_policy="omit")
        p_rows.append(
            {
                "cohort": keys[0],
                "baseline_model": keys[1],
                "comparison_model": keys[2],
                "mean_delta_c_index": float(sub["delta_c_index"].mean()),
                "sd_delta_c_index": float(sub["delta_c_index"].std()),
                "median_delta_c_index": float(sub["delta_c_index"].median()),
                "p_ttest_delta_gt_0_two_sided": float(stat.pvalue),
                "n_repeats": int(len(sub)),
            }
        )
    out = pd.DataFrame(p_rows)
    out["q"] = bh_qvalues(out["p_ttest_delta_gt_0_two_sided"])
    return out.sort_values(["cohort", "mean_delta_c_index"], ascending=[True, False])


def main() -> int:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    columns = pd.read_csv(DATA_PATH, nrows=0).columns.tolist()
    asl_cols = [
        col
        for col in columns
        if col.startswith("asl__") and not col.startswith("asl__original_shape_")
    ]
    usecols = [col for col in CLINICAL_COLS if col in columns] + asl_cols
    df = pd.read_csv(DATA_PATH, usecols=usecols, low_memory=False)

    df[TIME_COL] = pd.to_numeric(df[TIME_COL], errors="coerce")
    df[EVENT_COL] = pd.to_numeric(df[EVENT_COL], errors="coerce")
    df["clinical_WHO CNS Grade"] = pd.to_numeric(df["clinical_WHO CNS Grade"], errors="coerce")

    idhwt = df["clinical_IDH"].astype(str).str.lower().eq("wildtype")
    grade4 = df["clinical_WHO CNS Grade"].eq(4)
    gtr_str = df["clinical_EOR"].isin(["GTR", "STR"])
    alps_success = df["alps_status"].eq("success") & pd.to_numeric(df["alps"], errors="coerce").notna()

    experiments = [
        {
            "cohort": "idhwt_grade4_gtr_str_all_asl",
            "mask": idhwt & grade4 & gtr_str,
            "models": ["clinical_volume", "clinical_volume_asl"],
        },
        {
            "cohort": "idhwt_grade4_gtr_str_alps_success",
            "mask": idhwt & grade4 & gtr_str & alps_success,
            "models": [
                "clinical_volume",
                "clinical_volume_alps",
                "clinical_volume_asl",
                "clinical_volume_asl_alps",
            ],
        },
        {
            "cohort": "idhwt_grade4_all_eor_alps_success_sensitivity",
            "mask": idhwt & grade4 & alps_success,
            "models": [
                "clinical_volume",
                "clinical_volume_alps",
                "clinical_volume_asl",
                "clinical_volume_asl_alps",
            ],
        },
    ]

    all_folds = []
    all_predictions = []
    all_selected = []
    all_coefs = []
    cohort_info = []
    for spec in experiments:
        cohort_df = df.loc[spec["mask"]].copy()
        cohort_info.append(
            {
                "cohort": spec["cohort"],
                "n": int(len(cohort_df)),
                "events": int(pd.to_numeric(cohort_df[EVENT_COL], errors="coerce").eq(1).sum()),
                "median_os_days": float(pd.to_numeric(cohort_df[TIME_COL], errors="coerce").median()),
                "models": spec["models"],
            }
        )
        folds, predictions, selected, coefs = run_experiment(
            df,
            spec["cohort"],
            spec["mask"],
            spec["models"],
            asl_cols,
            n_repeats=20,
            n_splits=5,
            alpha=1.0,
        )
        all_folds.append(folds)
        all_predictions.append(predictions)
        all_selected.append(selected)
        all_coefs.append(coefs)

    folds = pd.concat(all_folds, ignore_index=True)
    predictions = pd.concat(all_predictions, ignore_index=True)
    selected = pd.concat([table for table in all_selected if not table.empty], ignore_index=True)
    coefs = pd.concat(all_coefs, ignore_index=True)

    performance = aggregate_performance(folds, predictions)
    deltas = pd.concat(
        [
            paired_model_deltas(
                predictions[predictions["cohort"].eq("idhwt_grade4_gtr_str_all_asl")],
                "clinical_volume",
            ),
            paired_model_deltas(
                predictions[predictions["cohort"].eq("idhwt_grade4_gtr_str_alps_success")],
                "clinical_volume",
            ),
            paired_model_deltas(
                predictions[predictions["cohort"].eq("idhwt_grade4_all_eor_alps_success_sensitivity")],
                "clinical_volume",
            ),
        ],
        ignore_index=True,
    )

    folds.to_csv(OUTDIR / "survival_experiment_fold_results.csv", index=False)
    predictions.to_csv(OUTDIR / "survival_experiment_oof_predictions.csv", index=False)
    performance.to_csv(OUTDIR / "survival_experiment_performance.csv", index=False)
    deltas.to_csv(OUTDIR / "survival_experiment_model_deltas.csv", index=False)
    selected.to_csv(OUTDIR / "survival_experiment_selected_asl_feature_frequency.csv", index=False)
    coefs.to_csv(OUTDIR / "survival_experiment_coefficients_by_fold.csv", index=False)

    selected_top = (
        selected.sort_values(["cohort", "model", "selected_folds"], ascending=[True, True, False])
        .groupby(["cohort", "model"], group_keys=False)
        .head(20)
    )
    selected_top.to_csv(OUTDIR / "survival_experiment_top_selected_asl_features.csv", index=False)

    summary = {
        "cohort_info": cohort_info,
        "asl_feature_count_used_excluding_shape": int(len(asl_cols)),
        "repeats": 20,
        "folds_per_repeat": 5,
        "performance": performance.to_dict(orient="records"),
        "model_deltas": deltas.to_dict(orient="records"),
        "top_selected_asl_features": selected_top.head(40).to_dict(orient="records"),
        "outputs": {
            "performance": str(OUTDIR / "survival_experiment_performance.csv"),
            "model_deltas": str(OUTDIR / "survival_experiment_model_deltas.csv"),
            "selected_asl_features": str(OUTDIR / "survival_experiment_selected_asl_feature_frequency.csv"),
            "oof_predictions": str(OUTDIR / "survival_experiment_oof_predictions.csv"),
        },
    }
    (OUTDIR / "survival_experiment_summary.json").write_text(json.dumps(summary, indent=2))

    print(json.dumps({"cohort_info": cohort_info, "performance": summary["performance"], "model_deltas": summary["model_deltas"]}, indent=2))
    print(f"\nWrote survival experiments to {OUTDIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
