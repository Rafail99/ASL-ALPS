from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/matplotlib-codex")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from run_ucsf_asl_alps_six_classifier_experiments import (
    EVENT_COL,
    HORIZON_DAYS,
    ID_COL,
    N_REPEATS,
    N_SPLITS,
    TIME_COL,
    build_matrix,
    classifier_factory,
    classifier_score,
    make_fixed_time_endpoint,
    prepare_asl_classification_train_test,
)
from run_ucsf_asl_alps_survival_experiments import CLINICAL_COLS, WORKDIR, feature_parts


DATA_PATH = (
    WORKDIR
    / "radiomics_outputs"
    / "study_tables"
    / "fsl_alps_sensitivity"
    / "ucsf_full_study_radiomics_clinical_fsl_alps.csv.gz"
)
OUTDIR = (
    WORKDIR
    / "radiomics_outputs"
    / "study_tables"
    / "manuscript_ready"
    / "pfi_explainability"
)

COHORT_NAME = "idhwt_grade4_gtr_str_all_asl_12mo"
MODEL_BLOCKS = ["core_clinical_asl", "asl_only"]
CLASSIFIERS = ["random_forest", "extra_trees"]
N_PERMUTATIONS = 20


def load_data() -> tuple[pd.DataFrame, list[str]]:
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
    return df, asl_cols


def cohort_mask(df: pd.DataFrame) -> pd.Series:
    idhwt = df["clinical_IDH"].astype(str).str.lower().eq("wildtype")
    grade4 = df["clinical_WHO CNS Grade"].eq(4)
    gtr_str = df["clinical_EOR"].isin(["GTR", "STR"])
    _, known = make_fixed_time_endpoint(df, HORIZON_DAYS)
    return idhwt & grade4 & gtr_str & known


def auc_or_nan(y: np.ndarray, score: np.ndarray) -> float:
    if len(np.unique(y)) < 2:
        return np.nan
    return float(roc_auc_score(y, score))


def build_pfi_matrix(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    y_train: np.ndarray,
    model_block: str,
    asl_cols: list[str],
    max_asl_features: int,
) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    if model_block == "asl_only":
        asl_train, asl_test, selected_asl, _ = prepare_asl_classification_train_test(
            train_df,
            test_df,
            y_train,
            asl_cols,
            max_features=max_asl_features,
        )
        return asl_train, asl_test, [f"asl::{feature}" for feature in selected_asl], selected_asl

    return build_matrix(
        train_df,
        test_df,
        y_train,
        model_block,
        asl_cols,
        max_asl_features=max_asl_features,
    )


def compute_pfi() -> tuple[pd.DataFrame, pd.DataFrame]:
    df, asl_cols = load_data()
    endpoint, _ = make_fixed_time_endpoint(df, HORIZON_DAYS)
    cohort = df.loc[cohort_mask(df)].copy()
    cohort["endpoint_12mo_mortality"] = endpoint.loc[cohort.index].astype(int)
    y = cohort["endpoint_12mo_mortality"].to_numpy(dtype=int)
    max_asl_features = 12

    rows: list[dict[str, object]] = []
    rng = np.random.default_rng(2026052801)
    for repeat in range(N_REPEATS):
        splitter = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=202605060 + repeat)
        for fold, (train_idx, test_idx) in enumerate(splitter.split(cohort, y), start=1):
            train_df = cohort.iloc[train_idx].copy()
            test_df = cohort.iloc[test_idx].copy()
            y_train = train_df["endpoint_12mo_mortality"].to_numpy(dtype=int)
            y_test = test_df["endpoint_12mo_mortality"].to_numpy(dtype=int)
            for model_block in MODEL_BLOCKS:
                x_train, x_test, names, selected_asl = build_pfi_matrix(
                    train_df,
                    test_df,
                    y_train,
                    model_block,
                    asl_cols,
                    max_asl_features=max_asl_features,
                )
                asl_name_to_col = {
                    name.removeprefix("asl::"): idx
                    for idx, name in enumerate(names)
                    if name.startswith("asl::")
                }
                for clf_name in CLASSIFIERS:
                    clf = classifier_factory(clf_name, random_state=202605060 + repeat * 10 + fold)
                    clf.fit(x_train, y_train)
                    baseline_score = classifier_score(clf, x_test)
                    baseline_auc = auc_or_nan(y_test, baseline_score)
                    if not np.isfinite(baseline_auc):
                        continue
                    for feature in selected_asl:
                        col = asl_name_to_col[feature]
                        perm_aucs = []
                        for _ in range(N_PERMUTATIONS):
                            x_perm = x_test.copy()
                            x_perm[:, col] = rng.permutation(x_perm[:, col])
                            perm_aucs.append(auc_or_nan(y_test, classifier_score(clf, x_perm)))
                        perm_aucs_arr = np.asarray(perm_aucs, dtype=float)
                        row = {
                            "cohort": COHORT_NAME,
                            "model_block": model_block,
                            "classifier": clf_name,
                            "repeat": repeat + 1,
                            "fold": fold,
                            "n_train": int(len(train_df)),
                            "n_test": int(len(test_df)),
                            "positive_test": int(y_test.sum()),
                            "baseline_fold_auc": baseline_auc,
                            "feature": feature,
                            "permuted_auc_mean": float(np.nanmean(perm_aucs_arr)),
                            "permuted_auc_sd": float(np.nanstd(perm_aucs_arr, ddof=1)),
                            "auc_drop_mean": float(baseline_auc - np.nanmean(perm_aucs_arr)),
                            "auc_drop_sd": float(np.nanstd(baseline_auc - perm_aucs_arr, ddof=1)),
                            "n_permutations": N_PERMUTATIONS,
                        }
                        row.update(feature_parts(feature))
                        rows.append(row)

    fold_pfi = pd.DataFrame(rows)
    if fold_pfi.empty:
        return fold_pfi, pd.DataFrame()

    possible_folds = N_REPEATS * N_SPLITS
    summary = (
        fold_pfi.groupby(
            ["model_block", "classifier", "feature", "image_type", "feature_class", "feature_name"],
            dropna=False,
        )
        .agg(
            selected_folds=("auc_drop_mean", "count"),
            mean_auc_drop=("auc_drop_mean", "mean"),
            median_auc_drop=("auc_drop_mean", "median"),
            sd_auc_drop=("auc_drop_mean", "std"),
            mean_permuted_auc=("permuted_auc_mean", "mean"),
            mean_baseline_auc=("baseline_fold_auc", "mean"),
            positive_importance_fraction=("auc_drop_mean", lambda s: float((s > 0).mean())),
        )
        .reset_index()
    )
    summary["selected_fraction"] = summary["selected_folds"] / possible_folds
    summary = summary.sort_values(
        ["model_block", "classifier", "mean_auc_drop", "selected_fraction"],
        ascending=[True, True, False, False],
    ).reset_index(drop=True)
    return fold_pfi, summary


def block_label(model_block: str) -> str:
    if model_block == "core_clinical_asl":
        return "Core + ASL"
    if model_block == "asl_only":
        return "ASL only"
    return model_block.replace("_", " ")


def plot_summary(summary: pd.DataFrame) -> None:
    if summary.empty:
        return
    for model_block in MODEL_BLOCKS:
        for clf_name in CLASSIFIERS:
            sub = (
                summary[summary["model_block"].eq(model_block) & summary["classifier"].eq(clf_name)]
                .sort_values("mean_auc_drop", ascending=False)
                .head(15)
                .iloc[::-1]
                .copy()
            )
            if sub.empty:
                continue
            labels = [
                f"{row.feature_class.upper()} {row.feature_name}\n{row.image_type}"
                for row in sub.itertuples(index=False)
            ]
            colors = [
                "#B23A48"
                if row.feature_class == "glszm"
                else "#3478A8"
                if row.feature_class == "glrlm"
                else "#2E8B57"
                for row in sub.itertuples(index=False)
            ]
            fig, ax = plt.subplots(figsize=(8.2, 6.2))
            ax.barh(labels, sub["mean_auc_drop"], color=colors)
            ax.axvline(0, color="#111827", lw=0.8)
            ax.set_xlabel("Mean held-out AUC decrease after permutation")
            ax.set_title(
                f"ASL radiomics permutation feature importance "
                f"({block_label(model_block)}, {clf_name.replace('_', ' ')})"
            )
            ax.grid(axis="x", color="#E5E7EB", lw=0.8)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            for i, row in enumerate(sub.itertuples(index=False)):
                ax.text(
                    row.mean_auc_drop + 0.001,
                    i,
                    f"sel {100 * row.selected_fraction:.0f}%",
                    va="center",
                    fontsize=7.8,
                    color="#374151",
                )
            fig.tight_layout()
            stem = f"asl_pfi_{model_block}_{clf_name}"
            fig.savefig(OUTDIR / f"{stem}.png", dpi=300, bbox_inches="tight")
            fig.savefig(OUTDIR / f"{stem}.svg", bbox_inches="tight")
            if model_block == "core_clinical_asl":
                fig.savefig(OUTDIR / f"asl_pfi_{clf_name}.png", dpi=300, bbox_inches="tight")
                fig.savefig(OUTDIR / f"asl_pfi_{clf_name}.svg", bbox_inches="tight")
            plt.close(fig)


def main() -> int:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    fold_pfi, summary = compute_pfi()
    fold_pfi.to_csv(OUTDIR / "asl_pfi_fold_level.csv", index=False)
    summary.to_csv(OUTDIR / "asl_pfi_summary.csv", index=False)
    plot_summary(summary)
    report = {
        "method": "Simple cross-validated permutation feature importance on held-out folds",
        "ranking": "Features are ranked by mean held-out AUC decrease after permutation; selection frequency is reported but not used as a weight.",
        "cohort": COHORT_NAME,
        "model_blocks": MODEL_BLOCKS,
        "classifiers": CLASSIFIERS,
        "n_repeats": N_REPEATS,
        "n_splits": N_SPLITS,
        "n_permutations_per_feature_per_fold": N_PERMUTATIONS,
        "outputs": {
            "fold_level": str(OUTDIR / "asl_pfi_fold_level.csv"),
            "summary": str(OUTDIR / "asl_pfi_summary.csv"),
            "primary_random_forest_figure": str(OUTDIR / "asl_pfi_core_clinical_asl_random_forest.png"),
            "primary_extra_trees_figure": str(OUTDIR / "asl_pfi_core_clinical_asl_extra_trees.png"),
            "asl_only_random_forest_figure": str(OUTDIR / "asl_pfi_asl_only_random_forest.png"),
            "asl_only_extra_trees_figure": str(OUTDIR / "asl_pfi_asl_only_extra_trees.png"),
        },
    }
    (OUTDIR / "asl_pfi_method_summary.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    if not summary.empty:
        display_cols = [
            "feature",
            "selected_folds",
            "selected_fraction",
            "mean_auc_drop",
            "positive_importance_fraction",
        ]
        for model_block in MODEL_BLOCKS:
            for clf_name in CLASSIFIERS:
                print(f"\nTop {block_label(model_block)} {clf_name.replace('_', ' ')} PFI features:")
                print(
                    summary[summary["model_block"].eq(model_block) & summary["classifier"].eq(clf_name)]
                    .head(12)[display_cols]
                    .to_string(index=False)
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
