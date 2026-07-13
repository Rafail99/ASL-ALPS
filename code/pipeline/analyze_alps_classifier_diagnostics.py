from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from run_ucsf_asl_alps_six_classifier_experiments import (
    HORIZON_DAYS,
    N_REPEATS,
    N_SPLITS,
    OUTDIR as SIX_CLASSIFIER_OUTDIR,
    build_matrix,
    classifier_factory,
    classifier_score,
    make_fixed_time_endpoint,
)
from run_ucsf_asl_alps_survival_experiments import CLINICAL_COLS, DATA_PATH, ID_COL, WORKDIR


OUTDIR = WORKDIR / "radiomics_outputs" / "study_tables" / "alps_classifier_diagnostics"
DIAGNOSTIC_CLASSIFIERS = [
    "logistic_l2",
    "elastic_net_logistic",
    "linear_svm",
    "random_forest",
    "extra_trees",
]


def auc_from_estimator(estimator, x: np.ndarray, y: np.ndarray) -> float:
    score = classifier_score(estimator, x)
    return float(roc_auc_score(y, score))


def alps_only_permutation_auc_drop(
    estimator,
    x: np.ndarray,
    y: np.ndarray,
    feature_idx: int,
    rng: np.random.Generator,
    n_repeats: int = 50,
) -> tuple[np.ndarray, np.ndarray]:
    baseline = auc_from_estimator(estimator, x, y)
    drops = np.zeros(n_repeats, dtype=float)
    for repeat in range(n_repeats):
        x_perm = x.copy()
        x_perm[:, feature_idx] = rng.permutation(x_perm[:, feature_idx])
        drops[repeat] = baseline - auc_from_estimator(estimator, x_perm, y)
    return drops.mean(), drops.std(ddof=1)


def summarize(values: pd.Series) -> dict[str, float]:
    numeric = pd.to_numeric(values, errors="coerce").dropna()
    if numeric.empty:
        return {
            "mean": np.nan,
            "median": np.nan,
            "sd": np.nan,
            "positive_fraction": np.nan,
            "negative_fraction": np.nan,
            "zero_fraction": np.nan,
        }
    return {
        "mean": float(numeric.mean()),
        "median": float(numeric.median()),
        "sd": float(numeric.std(ddof=1)) if len(numeric) > 1 else 0.0,
        "positive_fraction": float((numeric > 1e-8).mean()),
        "negative_fraction": float((numeric < -1e-8).mean()),
        "zero_fraction": float((numeric.abs() <= 1e-8).mean()),
    }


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
    df["clinical_OS"] = pd.to_numeric(df["clinical_OS"], errors="coerce")
    df["clinical_1-dead 0-alive"] = pd.to_numeric(df["clinical_1-dead 0-alive"], errors="coerce")
    df["clinical_WHO CNS Grade"] = pd.to_numeric(df["clinical_WHO CNS Grade"], errors="coerce")
    df["alps"] = pd.to_numeric(df["alps"], errors="coerce")

    endpoint, known = make_fixed_time_endpoint(df, HORIZON_DAYS)
    idhwt = df["clinical_IDH"].astype(str).str.lower().eq("wildtype")
    grade4 = df["clinical_WHO CNS Grade"].eq(4)
    gtr_str = df["clinical_EOR"].isin(["GTR", "STR"])
    alps_success = df["alps_status"].eq("success") & df["alps"].notna()
    cohort = df.loc[idhwt & grade4 & gtr_str & alps_success & known].copy()
    cohort["endpoint_12mo_mortality"] = endpoint.loc[cohort.index].astype(int)
    max_asl = 12 if len(cohort) >= 180 else 8

    rows = []
    y_all = cohort["endpoint_12mo_mortality"].to_numpy(dtype=int)
    for repeat in range(N_REPEATS):
        splitter = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=202605060 + repeat)
        for fold, (train_idx, test_idx) in enumerate(splitter.split(cohort, y_all), start=1):
            train_df = cohort.iloc[train_idx].copy()
            test_df = cohort.iloc[test_idx].copy()
            y_train = train_df["endpoint_12mo_mortality"].to_numpy(dtype=int)
            y_test = test_df["endpoint_12mo_mortality"].to_numpy(dtype=int)

            for block in ["core_clinical_alps", "core_clinical_asl_alps"]:
                x_train, x_test, names, selected_asl = build_matrix(
                    train_df,
                    test_df,
                    y_train,
                    block,
                    asl_cols,
                    max_asl_features=max_asl,
                )
                alps_idx = names.index("alps::alps")

                for clf_name in DIAGNOSTIC_CLASSIFIERS:
                    model = classifier_factory(clf_name, random_state=202605060 + repeat * 10 + fold)
                    model.fit(x_train, y_train)
                    score = classifier_score(model, x_test)
                    fold_auc = float(roc_auc_score(y_test, score))

                    coef = np.nan
                    if hasattr(model, "coef_"):
                        coef = float(np.ravel(model.coef_)[alps_idx])

                    alps_perm_mean = np.nan
                    alps_perm_sd = np.nan
                    rank = np.nan
                    if clf_name in {"random_forest", "extra_trees"}:
                        alps_perm_mean, alps_perm_sd = alps_only_permutation_auc_drop(
                            model,
                            x_test,
                            y_test,
                            alps_idx,
                            rng=np.random.default_rng(202605060 + repeat * 100 + fold),
                            n_repeats=50,
                        )
                        if hasattr(model, "feature_importances_"):
                            order = np.argsort(model.feature_importances_)[::-1]
                            rank = int(np.where(order == alps_idx)[0][0] + 1)

                    rows.append(
                        {
                            "cohort": "idhwt_grade4_gtr_str_alps_success_12mo",
                            "model_block": block,
                            "classifier": clf_name,
                            "repeat": repeat + 1,
                            "fold": fold,
                            "n_train": int(len(train_df)),
                            "n_test": int(len(test_df)),
                            "positive_train": int(y_train.sum()),
                            "positive_test": int(y_test.sum()),
                            "n_features": int(len(names)),
                            "n_selected_asl": int(len(selected_asl)),
                            "alps_feature_index": int(alps_idx),
                            "alps_coefficient_or_weight": coef,
                            "fold_auc": fold_auc,
                            "alps_permutation_auc_drop": alps_perm_mean,
                            "alps_permutation_auc_drop_sd": alps_perm_sd,
                            "alps_permutation_rank": rank,
                        }
                    )

    detail = pd.DataFrame(rows)
    detail.to_csv(OUTDIR / "alps_fold_level_coefficients_and_permutation.csv", index=False)

    summary_rows = []
    for keys, sub in detail.groupby(["model_block", "classifier"]):
        coef_stats = summarize(sub["alps_coefficient_or_weight"])
        perm_stats = summarize(sub["alps_permutation_auc_drop"])
        summary_rows.append(
            {
                "model_block": keys[0],
                "classifier": keys[1],
                "n_folds": int(len(sub)),
                "mean_fold_auc": float(sub["fold_auc"].mean()),
                "mean_n_features": float(sub["n_features"].mean()),
                "alps_coef_mean": coef_stats["mean"],
                "alps_coef_median": coef_stats["median"],
                "alps_coef_sd": coef_stats["sd"],
                "alps_coef_positive_fraction": coef_stats["positive_fraction"],
                "alps_coef_negative_fraction": coef_stats["negative_fraction"],
                "alps_coef_zero_fraction": coef_stats["zero_fraction"],
                "alps_perm_auc_drop_mean": perm_stats["mean"],
                "alps_perm_auc_drop_median": perm_stats["median"],
                "alps_perm_auc_drop_sd": perm_stats["sd"],
                "alps_perm_positive_fraction": perm_stats["positive_fraction"],
                "alps_perm_negative_fraction": perm_stats["negative_fraction"],
                "alps_perm_zero_fraction": perm_stats["zero_fraction"],
                "alps_perm_rank_mean": float(sub["alps_permutation_rank"].mean()),
                "alps_perm_rank_median": float(sub["alps_permutation_rank"].median()),
            }
        )
    summary = pd.DataFrame(summary_rows).sort_values(["model_block", "classifier"])
    summary.to_csv(OUTDIR / "alps_classifier_diagnostic_summary.csv", index=False)

    payload = {
        "cohort": {
            "n": int(len(cohort)),
            "positive_12mo_mortality": int(cohort["endpoint_12mo_mortality"].sum()),
            "negative_12mo_mortality": int((cohort["endpoint_12mo_mortality"] == 0).sum()),
            "source_data": str(DATA_PATH),
            "six_classifier_outdir": str(SIX_CLASSIFIER_OUTDIR),
        },
        "summary": summary.to_dict(orient="records"),
        "outputs": {
            "detail": str(OUTDIR / "alps_fold_level_coefficients_and_permutation.csv"),
            "summary": str(OUTDIR / "alps_classifier_diagnostic_summary.csv"),
        },
    }
    (OUTDIR / "alps_classifier_diagnostics.json").write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
