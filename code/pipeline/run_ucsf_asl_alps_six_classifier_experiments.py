from __future__ import annotations

import json
import os
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.feature_selection import f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import LinearSVC, SVC

from run_ucsf_asl_alps_survival_experiments import (
    CLINICAL_COLS,
    DATA_PATH,
    ID_COL,
    WORKDIR,
    bh_qvalues,
    feature_parts,
    fit_matrix_spec,
    transform_matrix,
)


OUTDIR = Path(
    os.environ.get(
        "UCSF_SIX_CLASSIFIER_OUTDIR",
        str(WORKDIR / "radiomics_outputs" / "study_tables" / "six_classifier_experiments"),
    )
)
TIME_COL = "clinical_OS"
EVENT_COL = "clinical_1-dead 0-alive"
HORIZON_DAYS = 365
warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn.linear_model._logistic")

N_REPEATS = 5
N_SPLITS = 5
CLASSIFIERS = [
    "logistic_l2",
    "elastic_net_logistic",
    "linear_svm",
    "rbf_svm",
    "random_forest",
    "extra_trees",
]


def make_adjustment_features(df: pd.DataFrame, adjustment: str) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    out["age_at_mri"] = pd.to_numeric(df["clinical_Age at MRI"], errors="coerce")
    out["sex_male"] = df["clinical_Sex"].astype(str).str.upper().eq("M").astype(float)
    mgmt = df["clinical_MGMT status"].astype(str).str.lower()
    out["mgmt_positive"] = mgmt.eq("positive").astype(float)
    out["mgmt_unknown_or_indeterminate"] = (~mgmt.isin(["positive", "negative"])).astype(float)
    out["eor_gtr"] = df["clinical_EOR"].astype(str).str.upper().eq("GTR").astype(float)

    if adjustment == "extended":
        volume = pd.to_numeric(df["asl__original_shape_MeshVolume"], errors="coerce")
        out["log_tumor_volume"] = np.log1p(volume)
        out["tumor_sphericity"] = pd.to_numeric(df["asl__original_shape_Sphericity"], errors="coerce")
    elif adjustment != "core":
        raise ValueError(f"Unknown adjustment set: {adjustment}")
    return out


def make_fixed_time_endpoint(df: pd.DataFrame, horizon_days: int) -> tuple[pd.Series, pd.Series]:
    time = pd.to_numeric(df[TIME_COL], errors="coerce")
    event = pd.to_numeric(df[EVENT_COL], errors="coerce")
    y = (event.eq(1) & (time <= horizon_days)).astype(float)
    known = (event.eq(1) | (time >= horizon_days)) & time.notna() & event.isin([0, 1])
    return y, known


def prepare_asl_classification_train_test(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    y_train: np.ndarray,
    asl_cols: list[str],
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

    f_scores, p_values = f_classif(train, y_train)
    p_values = np.where(np.isfinite(p_values), p_values, 1.0)
    f_scores = np.where(np.isfinite(f_scores), f_scores, 0.0)
    score = pd.DataFrame({"feature": kept_cols, "f_score": f_scores, "p": p_values})
    score["abs_auc_delta"] = [
        abs(univariate_auc(train[:, i], y_train) - 0.5) for i in range(train.shape[1])
    ]
    score = score.sort_values(["p", "abs_auc_delta"], ascending=[True, False]).reset_index(drop=True)

    candidates = score.head(min(candidate_pool, len(score)))
    feature_to_index = {feature: idx for idx, feature in enumerate(kept_cols)}
    selected_indices: list[int] = []
    selected_features: list[str] = []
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


def univariate_auc(x: np.ndarray, y: np.ndarray) -> float:
    if len(np.unique(y)) < 2 or len(np.unique(x)) < 2:
        return 0.5
    try:
        return float(roc_auc_score(y, x))
    except Exception:
        return 0.5


def build_matrix(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    y_train: np.ndarray,
    model_block: str,
    asl_cols: list[str],
    max_asl_features: int,
) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    adjustment = "extended" if model_block.startswith("extended_") else "core"
    clinical_train = make_adjustment_features(train_df, adjustment)
    clinical_test = make_adjustment_features(test_df, adjustment)
    base_names = list(clinical_train.columns)
    base_spec = fit_matrix_spec(clinical_train, base_names)
    x_train_parts = [transform_matrix(clinical_train, base_spec)]
    x_test_parts = [transform_matrix(clinical_test, base_spec)]
    names = [f"{adjustment}_adjustment::{name}" for name in base_names]
    selected_asl: list[str] = []

    if "alps" in model_block:
        alps_train = pd.DataFrame({"alps": pd.to_numeric(train_df["alps"], errors="coerce")}, index=train_df.index)
        alps_test = pd.DataFrame({"alps": pd.to_numeric(test_df["alps"], errors="coerce")}, index=test_df.index)
        alps_spec = fit_matrix_spec(alps_train, ["alps"])
        x_train_parts.append(transform_matrix(alps_train, alps_spec))
        x_test_parts.append(transform_matrix(alps_test, alps_spec))
        names.append("alps::alps")

    if "asl" in model_block:
        asl_train, asl_test, selected_asl, _ = prepare_asl_classification_train_test(
            train_df,
            test_df,
            y_train,
            asl_cols,
            max_features=max_asl_features,
        )
        x_train_parts.append(asl_train)
        x_test_parts.append(asl_test)
        names.extend([f"asl::{feature}" for feature in selected_asl])

    return np.column_stack(x_train_parts), np.column_stack(x_test_parts), names, selected_asl


def classifier_factory(name: str, random_state: int):
    if name == "logistic_l2":
        return LogisticRegression(
            penalty="l2",
            C=1.0,
            solver="liblinear",
            class_weight="balanced",
            max_iter=2000,
            random_state=random_state,
        )
    if name == "elastic_net_logistic":
        return LogisticRegression(
            penalty="elasticnet",
            C=0.5,
            l1_ratio=0.5,
            solver="saga",
            class_weight="balanced",
            max_iter=5000,
            random_state=random_state,
        )
    if name == "linear_svm":
        return LinearSVC(C=0.5, class_weight="balanced", max_iter=10000, random_state=random_state)
    if name == "rbf_svm":
        return SVC(C=1.0, kernel="rbf", gamma="scale", class_weight="balanced", random_state=random_state)
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=150,
            max_features="sqrt",
            min_samples_leaf=3,
            class_weight="balanced_subsample",
            n_jobs=2,
            random_state=random_state,
        )
    if name == "extra_trees":
        return ExtraTreesClassifier(
            n_estimators=150,
            max_features="sqrt",
            min_samples_leaf=3,
            class_weight="balanced",
            n_jobs=2,
            random_state=random_state,
        )
    raise ValueError(name)


def classifier_score(model, x: np.ndarray) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(x)[:, 1]
    if hasattr(model, "decision_function"):
        return model.decision_function(x)
    return model.predict(x)


def fold_metrics(y_true: np.ndarray, score: np.ndarray) -> dict[str, float]:
    pred = (score >= np.median(score)).astype(int)
    if len(np.unique(y_true)) == 2:
        auc = roc_auc_score(y_true, score)
        ap = average_precision_score(y_true, score)
    else:
        auc = np.nan
        ap = np.nan
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) else np.nan
    specificity = tn / (tn + fp) if (tn + fp) else np.nan
    out = {
        "roc_auc": float(auc),
        "average_precision": float(ap),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "sensitivity_median_threshold": float(sensitivity),
        "specificity_median_threshold": float(specificity),
    }
    if np.nanmin(score) >= 0 and np.nanmax(score) <= 1:
        out["brier_score"] = float(brier_score_loss(y_true, score))
    else:
        out["brier_score"] = np.nan
    return out


def run_classifier_experiment(
    df: pd.DataFrame,
    cohort_name: str,
    cohort_mask: pd.Series,
    model_blocks: list[str],
    asl_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    endpoint, known = make_fixed_time_endpoint(df, HORIZON_DAYS)
    cohort = df.loc[cohort_mask & known].copy()
    cohort["endpoint_12mo_mortality"] = endpoint.loc[cohort.index].astype(int)
    max_asl = 12 if len(cohort) >= 180 else 8

    fold_rows = []
    pred_rows = []
    selected_counter: dict[str, Counter[str]] = defaultdict(Counter)
    for repeat in range(N_REPEATS):
        splitter = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=202605060 + repeat)
        y = cohort["endpoint_12mo_mortality"].to_numpy(dtype=int)
        for fold, (train_idx, test_idx) in enumerate(splitter.split(cohort, y), start=1):
            train_df = cohort.iloc[train_idx].copy()
            test_df = cohort.iloc[test_idx].copy()
            y_train = train_df["endpoint_12mo_mortality"].to_numpy(dtype=int)
            y_test = test_df["endpoint_12mo_mortality"].to_numpy(dtype=int)

            for block in model_blocks:
                x_train, x_test, names, selected_asl = build_matrix(
                    train_df,
                    test_df,
                    y_train,
                    block,
                    asl_cols,
                    max_asl_features=max_asl,
                )
                for feature in selected_asl:
                    selected_counter[f"{cohort_name}::{block}"][feature] += 1
                for clf_name in CLASSIFIERS:
                    clf = classifier_factory(clf_name, random_state=202605060 + repeat * 10 + fold)
                    clf.fit(x_train, y_train)
                    score = classifier_score(clf, x_test)
                    metrics = fold_metrics(y_test, score)
                    fold_rows.append(
                        {
                            "cohort": cohort_name,
                            "model_block": block,
                            "classifier": clf_name,
                            "repeat": repeat + 1,
                            "fold": fold,
                            "n_train": int(len(train_df)),
                            "n_test": int(len(test_df)),
                            "positive_train": int(y_train.sum()),
                            "positive_test": int(y_test.sum()),
                            "n_features": int(len(names)),
                            **metrics,
                        }
                    )
                    for sample_id, truth, value in zip(test_df[ID_COL], y_test, score):
                        pred_rows.append(
                            {
                                "cohort": cohort_name,
                                "model_block": block,
                                "classifier": clf_name,
                                "repeat": repeat + 1,
                                "fold": fold,
                                "sample_id": sample_id,
                                "endpoint_12mo_mortality": int(truth),
                                "score": float(value),
                            }
                        )

    possible = N_REPEATS * N_SPLITS
    selected_rows = []
    for key, counter in selected_counter.items():
        cohort_key, block = key.split("::", 1)
        for feature, count in counter.most_common():
            row = {
                "cohort": cohort_key,
                "model_block": block,
                "feature": feature,
                "selected_folds": int(count),
                "selected_fraction": float(count / possible),
            }
            row.update(feature_parts(feature))
            selected_rows.append(row)

    return pd.DataFrame(fold_rows), pd.DataFrame(pred_rows), pd.DataFrame(selected_rows)


def aggregate_predictions(pred: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    repeat_rows = []
    for keys, sub in pred.groupby(["cohort", "model_block", "classifier", "repeat"]):
        y = sub["endpoint_12mo_mortality"].to_numpy(dtype=int)
        score = sub["score"].to_numpy(dtype=float)
        metrics = fold_metrics(y, score)
        repeat_rows.append(
            {
                "cohort": keys[0],
                "model_block": keys[1],
                "classifier": keys[2],
                "repeat": keys[3],
                **metrics,
            }
        )
    repeat_df = pd.DataFrame(repeat_rows)
    summary = (
        repeat_df.groupby(["cohort", "model_block", "classifier"])
        .agg(
            mean_roc_auc=("roc_auc", "mean"),
            sd_roc_auc=("roc_auc", "std"),
            median_roc_auc=("roc_auc", "median"),
            mean_average_precision=("average_precision", "mean"),
            mean_balanced_accuracy=("balanced_accuracy", "mean"),
            mean_brier_score=("brier_score", "mean"),
            repeats=("roc_auc", "count"),
        )
        .reset_index()
        .sort_values(["cohort", "model_block", "mean_roc_auc"], ascending=[True, True, False])
    )
    return repeat_df, summary


def paired_block_deltas(repeat_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (cohort, classifier), sub in repeat_df.groupby(["cohort", "classifier"]):
        for block in sorted(sub["model_block"].unique()):
            if block.startswith("core_"):
                baseline_block = "core_clinical"
            elif block.startswith("extended_"):
                baseline_block = "extended_clinical"
            else:
                continue
            if block == baseline_block:
                continue
            for repeat in sorted(sub["repeat"].unique()):
                base = sub[sub["model_block"].eq(baseline_block) & sub["repeat"].eq(repeat)]
                comp = sub[sub["model_block"].eq(block) & sub["repeat"].eq(repeat)]
                if base.empty or comp.empty:
                    continue
                rows.append(
                    {
                        "cohort": cohort,
                        "classifier": classifier,
                        "baseline_block": baseline_block,
                        "comparison_block": block,
                        "repeat": repeat,
                        "baseline_roc_auc": float(base["roc_auc"].iloc[0]),
                        "comparison_roc_auc": float(comp["roc_auc"].iloc[0]),
                        "delta_roc_auc": float(comp["roc_auc"].iloc[0] - base["roc_auc"].iloc[0]),
                    }
                )
    deltas = pd.DataFrame(rows)
    if deltas.empty:
        return deltas
    summaries = []
    for keys, sub in deltas.groupby(["cohort", "classifier", "baseline_block", "comparison_block"]):
        t = stats.ttest_1samp(sub["delta_roc_auc"], 0.0, nan_policy="omit")
        summaries.append(
            {
                "cohort": keys[0],
                "classifier": keys[1],
                "baseline_block": keys[2],
                "comparison_block": keys[3],
                "mean_delta_roc_auc": float(sub["delta_roc_auc"].mean()),
                "sd_delta_roc_auc": float(sub["delta_roc_auc"].std()),
                "median_delta_roc_auc": float(sub["delta_roc_auc"].median()),
                "p_ttest_delta_two_sided": float(t.pvalue),
                "n_repeats": int(len(sub)),
            }
        )
    out = pd.DataFrame(summaries)
    out["q"] = bh_qvalues(out["p_ttest_delta_two_sided"])
    return out.sort_values(["cohort", "comparison_block", "mean_delta_roc_auc"], ascending=[True, True, False])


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
    endpoint, known = make_fixed_time_endpoint(df, HORIZON_DAYS)

    experiments = [
        {
            "cohort": "idhwt_grade4_gtr_str_all_asl_12mo",
            "mask": idhwt & grade4 & gtr_str,
            "model_blocks": [
                "core_clinical",
                "core_clinical_asl",
            ],
        },
        {
            "cohort": "idhwt_grade4_gtr_str_alps_success_12mo",
            "mask": idhwt & grade4 & gtr_str & alps_success,
            "model_blocks": [
                "core_clinical",
                "core_clinical_alps",
                "core_clinical_asl",
                "core_clinical_asl_alps",
            ],
        },
    ]

    all_folds = []
    all_predictions = []
    all_selected = []
    cohort_info = []
    for spec in experiments:
        mask = spec["mask"] & known
        y = endpoint.loc[mask].astype(int)
        cohort_info.append(
            {
                "cohort": spec["cohort"],
                "n": int(mask.sum()),
                "positive_12mo_mortality": int(y.sum()),
                "negative_12mo_mortality": int((y == 0).sum()),
                "excluded_censored_before_12mo": int((spec["mask"] & ~known).sum()),
                "model_blocks": spec["model_blocks"],
            }
        )
        folds, predictions, selected = run_classifier_experiment(
            df,
            spec["cohort"],
            spec["mask"],
            spec["model_blocks"],
            asl_cols,
        )
        all_folds.append(folds)
        all_predictions.append(predictions)
        all_selected.append(selected)

    folds = pd.concat(all_folds, ignore_index=True)
    predictions = pd.concat(all_predictions, ignore_index=True)
    selected = pd.concat([item for item in all_selected if not item.empty], ignore_index=True)
    repeat_metrics, performance = aggregate_predictions(predictions)
    deltas = paired_block_deltas(repeat_metrics)

    folds.to_csv(OUTDIR / "six_classifier_fold_metrics.csv", index=False)
    predictions.to_csv(OUTDIR / "six_classifier_oof_predictions.csv", index=False)
    repeat_metrics.to_csv(OUTDIR / "six_classifier_repeat_metrics.csv", index=False)
    performance.to_csv(OUTDIR / "six_classifier_performance_summary.csv", index=False)
    deltas.to_csv(OUTDIR / "six_classifier_model_block_deltas.csv", index=False)
    selected.to_csv(OUTDIR / "six_classifier_selected_asl_feature_frequency.csv", index=False)
    top_selected = (
        selected.sort_values(["cohort", "model_block", "selected_folds"], ascending=[True, True, False])
        .groupby(["cohort", "model_block"], group_keys=False)
        .head(20)
    )
    top_selected.to_csv(OUTDIR / "six_classifier_top_selected_asl_features.csv", index=False)

    summary = {
        "endpoint": f"12-month mortality: death within {HORIZON_DAYS} days; censored before {HORIZON_DAYS} days excluded",
        "classifiers": CLASSIFIERS,
        "repeats": N_REPEATS,
        "folds_per_repeat": N_SPLITS,
        "cohort_info": cohort_info,
        "performance": performance.to_dict(orient="records"),
        "model_block_deltas": deltas.to_dict(orient="records"),
        "top_selected_asl_features": top_selected.head(40).to_dict(orient="records"),
        "outputs": {
            "performance": str(OUTDIR / "six_classifier_performance_summary.csv"),
            "deltas": str(OUTDIR / "six_classifier_model_block_deltas.csv"),
            "selected_features": str(OUTDIR / "six_classifier_selected_asl_feature_frequency.csv"),
            "predictions": str(OUTDIR / "six_classifier_oof_predictions.csv"),
        },
    }
    (OUTDIR / "six_classifier_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({"cohort_info": cohort_info, "performance_head": performance.head(20).to_dict(orient="records")}, indent=2))
    print(f"\nWrote six-classifier experiments to {OUTDIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
