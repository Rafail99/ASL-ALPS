from __future__ import annotations

import math
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/matplotlib-codex")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


WORKDIR = Path(os.environ.get("UCSF_PROJECT_ROOT", str(Path(__file__).resolve().parents[2])))
OUTDIR = WORKDIR / "radiomics_outputs" / "study_tables" / "manuscript_ready" / "final_figures"
CONTRA_PATIENTS = (
    WORKDIR
    / "radiomics_outputs"
    / "study_tables"
    / "fsl_alps_contralateral"
    / "contralateral_alps_patient_scores.csv"
)
EXPLAINABILITY = (
    WORKDIR
    / "radiomics_outputs"
    / "study_tables"
    / "manuscript_ready"
    / "figures_and_explainability"
    / "asl_feature_family_explainability_presentable.csv"
)


GROUP_ORDER = [
    "High ASL heterogeneity + low contralateral ALPS",
    "High ASL heterogeneity + high contralateral ALPS",
    "Low ASL heterogeneity + low contralateral ALPS",
    "Low ASL heterogeneity + high contralateral ALPS",
]
GROUP_COLORS = {
    "High ASL heterogeneity + low contralateral ALPS": "#B23A48",
    "High ASL heterogeneity + high contralateral ALPS": "#D98E04",
    "Low ASL heterogeneity + low contralateral ALPS": "#3478A8",
    "Low ASL heterogeneity + high contralateral ALPS": "#2E8B57",
}


def km_curve(time: np.ndarray, event: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(time)
    time = time[order]
    event = event[order]
    event_times = np.unique(time[event == 1])
    xs = [0.0]
    ys = [1.0]
    survival = 1.0
    for t in event_times:
        at_risk = np.sum(time >= t)
        deaths = np.sum((time == t) & (event == 1))
        if at_risk <= 0:
            continue
        xs.extend([float(t), float(t)])
        ys.extend([survival, survival * (1.0 - deaths / at_risk)])
        survival = ys[-1]
    xs.append(float(np.nanmax(time)))
    ys.append(survival)
    return np.asarray(xs), np.asarray(ys)


def median_km(time: np.ndarray, event: np.ndarray) -> float:
    xs, ys = km_curve(time, event)
    below = np.where(ys <= 0.5)[0]
    if len(below) == 0:
        return np.nan
    return float(xs[below[0]])


def multigroup_logrank(df: pd.DataFrame, group_col: str, time_col: str, event_col: str) -> tuple[float, float, int]:
    groups = list(df[group_col].dropna().unique())
    groups = [g for g in GROUP_ORDER if g in groups]
    k = len(groups)
    if k < 2:
        return np.nan, np.nan, 0

    observed = np.zeros(k)
    expected = np.zeros(k)
    variance = np.zeros((k, k))
    event_times = np.sort(df.loc[df[event_col].eq(1), time_col].dropna().unique())
    for t in event_times:
        n_at = np.array([((df[group_col].eq(g)) & (df[time_col] >= t)).sum() for g in groups], dtype=float)
        d_at = np.array(
            [((df[group_col].eq(g)) & (df[time_col].eq(t)) & (df[event_col].eq(1))).sum() for g in groups],
            dtype=float,
        )
        n_total = float(n_at.sum())
        d_total = float(d_at.sum())
        if n_total <= 1 or d_total <= 0:
            continue
        p = n_at / n_total
        observed += d_at
        expected += p * d_total
        factor = d_total * (n_total - d_total) / (n_total - 1.0)
        variance += factor * (np.diag(p) - np.outer(p, p))

    diff = observed[:-1] - expected[:-1]
    v = variance[:-1, :-1]
    try:
        chi2 = float(diff.T @ np.linalg.pinv(v) @ diff)
    except np.linalg.LinAlgError:
        return np.nan, np.nan, k - 1
    p_value = float(stats.chi2.sf(chi2, k - 1))
    return chi2, p_value, k - 1


def p_label(p: float) -> str:
    if not math.isfinite(p):
        return "p=NA"
    if p < 0.001:
        return "p<0.001"
    return f"p={p:.3f}"


def load_figure3_data() -> pd.DataFrame:
    df = pd.read_csv(CONTRA_PATIENTS)
    df["clinical_WHO CNS Grade"] = pd.to_numeric(df["clinical_WHO CNS Grade"], errors="coerce")
    df["clinical_OS"] = pd.to_numeric(df["clinical_OS"], errors="coerce")
    df["clinical_1-dead 0-alive"] = pd.to_numeric(df["clinical_1-dead 0-alive"], errors="coerce")
    valid = df["contralateral_alps_valid"].astype(str).str.lower().isin(["true", "1"])
    cohort = df[
        df["side_rule"].eq("strict80_marginclean")
        & df["clinical_IDH"].astype(str).str.lower().eq("wildtype")
        & df["clinical_WHO CNS Grade"].eq(4)
        & valid
    ].copy()
    cohort = cohort.dropna(subset=["clinical_OS", "clinical_1-dead 0-alive"])
    asl_cutpoint = float(cohort["asl_heterogeneity_z"].median())
    alps_cutpoint = float(cohort["contralateral_alps"].mean())
    cohort["figure3_high_asl_heterogeneity"] = cohort["asl_heterogeneity_z"] >= asl_cutpoint
    cohort["figure3_low_contralateral_alps"] = cohort["contralateral_alps"] <= alps_cutpoint
    cohort.attrs["asl_cutpoint"] = asl_cutpoint
    cohort.attrs["alps_cutpoint"] = alps_cutpoint
    cohort["group"] = np.select(
        [
            cohort["figure3_high_asl_heterogeneity"] & cohort["figure3_low_contralateral_alps"],
            cohort["figure3_high_asl_heterogeneity"] & ~cohort["figure3_low_contralateral_alps"],
            ~cohort["figure3_high_asl_heterogeneity"] & cohort["figure3_low_contralateral_alps"],
        ],
        GROUP_ORDER[:3],
        default=GROUP_ORDER[3],
    )
    return cohort


def figure3() -> None:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    cohort = load_figure3_data()
    asl_cutpoint = cohort.attrs["asl_cutpoint"]
    alps_cutpoint = cohort.attrs["alps_cutpoint"]
    chi2, logrank_p, df_logrank = multigroup_logrank(
        cohort,
        "group",
        "clinical_OS",
        "clinical_1-dead 0-alive",
    )
    risk_times = np.array([0, 180, 365, 540, 730, 900], dtype=float)

    fig = plt.figure(figsize=(9.2, 7.0), constrained_layout=False)
    gs = fig.add_gridspec(nrows=2, ncols=1, height_ratios=[4.4, 1.25], hspace=0.08)
    ax = fig.add_subplot(gs[0])
    risk_ax = fig.add_subplot(gs[1], sharex=ax)
    fig.subplots_adjust(left=0.23, right=0.98, top=0.86, bottom=0.12, hspace=0.08)

    summary_rows = []
    for group in GROUP_ORDER:
        sub = cohort[cohort["group"].eq(group)]
        if sub.empty:
            continue
        time = sub["clinical_OS"].to_numpy(dtype=float)
        event = sub["clinical_1-dead 0-alive"].to_numpy(dtype=int)
        x, y = km_curve(time, event)
        observed_median = float(np.median(time))
        km_median = median_km(time, event)
        label = f"{group} (n={len(sub)}, events={event.sum()}, median OS={observed_median:.0f} d)"
        ax.plot(x, y, drawstyle="steps-post", lw=2.35, color=GROUP_COLORS[group], label=label)
        summary_rows.append(
            {
                "group": group,
                "n": len(sub),
                "events": int(event.sum()),
                "observed_median_os_days": observed_median,
                "km_median_os_days": km_median,
            }
        )

    fig.suptitle(
        "Figure 3. Overall survival by ASL heterogeneity and contralateral DTI-ALPS phenotype",
        x=0.23,
        y=0.975,
        ha="left",
        fontsize=12.5,
        weight="bold",
    )
    fig.text(
        0.23,
        0.94,
        "IDH-wildtype WHO grade 4 glioblastoma, strict tumor-aware contralateral ALPS cohort",
        fontsize=9.5,
        color="#4B5563",
    )
    ax.text(
        0.985,
        0.09,
        f"Exploratory log-rank {p_label(logrank_p)}",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=9.5,
        color="#111827",
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#F8FAFC", "edgecolor": "#CBD5E1"},
    )
    ax.set_ylabel("Overall survival probability")
    ax.set_ylim(0.0, 1.04)
    ax.set_xlim(0, max(950, float(cohort["clinical_OS"].quantile(0.95))))
    ax.grid(axis="y", color="#E5E7EB", lw=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.99), fontsize=7.6, frameon=True, framealpha=0.95)
    plt.setp(ax.get_xticklabels(), visible=False)

    risk_ax.set_ylim(-0.6, len(GROUP_ORDER) - 0.15)
    risk_ax.set_yticks(range(len(GROUP_ORDER)))
    risk_ax.set_yticklabels([g.replace(" + ", "\n+ ") for g in GROUP_ORDER], fontsize=7.5)
    risk_ax.invert_yaxis()
    risk_ax.set_xlabel("Days from imaging")
    risk_ax.set_title("Number at risk", loc="left", fontsize=9.5, pad=3, weight="bold")
    risk_ax.set_xticks(risk_times)
    risk_ax.grid(axis="x", color="#E5E7EB", lw=0.8)
    for y, group in enumerate(GROUP_ORDER):
        sub = cohort[cohort["group"].eq(group)]
        for t in risk_times:
            n_at_risk = int((sub["clinical_OS"] >= t).sum())
            risk_ax.text(t, y, str(n_at_risk), ha="center", va="center", fontsize=8.2, color="#111827")
    for spine in ["top", "right", "left"]:
        risk_ax.spines[spine].set_visible(False)
    risk_ax.tick_params(axis="y", length=0)
    risk_ax.tick_params(axis="x", labelsize=8.5)

    fig.text(
        0.23,
        0.03,
        f"Definitions: high ASL heterogeneity >= cohort median ({asl_cutpoint:.2f}); low contralateral ALPS <= cohort mean ({alps_cutpoint:.2f}). Phenotype comparison is descriptive.",
        fontsize=8.2,
        color="#4B5563",
    )
    png = OUTDIR / "figure3_asl_contralateral_alps_km.png"
    svg = OUTDIR / "figure3_asl_contralateral_alps_km.svg"
    summary = OUTDIR / "figure3_asl_contralateral_alps_km_summary.csv"
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(svg, bbox_inches="tight")
    pd.DataFrame(summary_rows).assign(logrank_chi2=chi2, logrank_df=df_logrank, logrank_p=logrank_p).to_csv(summary, index=False)
    plt.close(fig)


def figure4() -> None:
    OUTDIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(EXPLAINABILITY).head(8).copy()
    df["selection_pct"] = df["max_selection_frequency"].astype(str).str.replace("%", "", regex=False).astype(float)
    df = df.sort_values("best_explainability_score", ascending=True)

    family_colors = {
        "Gray-level or zone non-uniformity": "#1F77B4",
        "Texture entropy / heterogeneity": "#D98E04",
        "Texture variance": "#7C3AED",
        "Signal magnitude / energy": "#6B7280",
        "Texture pattern": "#2E8B57",
    }
    colors = [family_colors.get(fam, "#64748B") for fam in df["feature_family"]]

    fig, ax = plt.subplots(figsize=(8.8, 5.7))
    fig.subplots_adjust(left=0.34, right=0.98, top=0.82, bottom=0.15)
    bars = ax.barh(df["feature_group"], df["best_explainability_score"], color=colors, height=0.68)
    fig.suptitle(
        "Figure 4. ASL radiomics explainability is concentrated in heterogeneity families",
        x=0.34,
        y=0.975,
        ha="left",
        fontsize=12.5,
        weight="bold",
    )
    fig.text(
        0.34,
        0.93,
        "Composite score integrates fold-wise selection stability, survival association, and 12-month discrimination",
        fontsize=9.5,
        color="#4B5563",
    )
    ax.set_xlabel("Composite explainability score")
    ax.set_xlim(0, 1.05)
    ax.grid(axis="x", color="#E5E7EB", lw=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, labelsize=8.6)
    ax.tick_params(axis="x", labelsize=8.5)

    for bar, (_, row) in zip(bars, df.iterrows()):
        score = float(row["best_explainability_score"])
        label = (
            f"selection {row['max_selection_frequency']} | "
            f"HR {float(row['best_core_adjusted_hr_per_sd']):.2f} | "
            f"AUC {float(row['best_12mo_auc']):.3f}"
        )
        ax.text(score + 0.015, bar.get_y() + bar.get_height() / 2, label, va="center", ha="left", fontsize=7.8, color="#111827")

    fig.text(
        0.34,
        0.035,
        "Dominant contributors are GLSZM gray-level non-uniformity and zone entropy; colors group related radiomic families.",
        fontsize=8.2,
        color="#4B5563",
    )

    png = OUTDIR / "figure4_asl_feature_family_explainability.png"
    svg = OUTDIR / "figure4_asl_feature_family_explainability.svg"
    csv = OUTDIR / "figure4_asl_feature_family_explainability_data.csv"
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(svg, bbox_inches="tight")
    df.sort_values("best_explainability_score", ascending=False).to_csv(csv, index=False)
    plt.close(fig)


def main() -> int:
    figure3()
    figure4()
    print(OUTDIR / "figure3_asl_contralateral_alps_km.png")
    print(OUTDIR / "figure3_asl_contralateral_alps_km.svg")
    print(OUTDIR / "figure4_asl_feature_family_explainability.png")
    print(OUTDIR / "figure4_asl_feature_family_explainability.svg")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
