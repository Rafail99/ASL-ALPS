#!/usr/bin/env python3
"""
Figures 2 and 3 regenerated on the N=322 primary ASL cohort.

Figure 2  composition and selection stability of the heterogeneity score, both endpoints,
          all 26 candidates, with membership of the original hard-coded ten marked.
Figure 3  time-varying hazard ratio by follow-up window (episode-split, volume-adjusted).

Inputs  oof_n322_selection_frequency_{365,OS}.csv, oof_n322_timevarying.csv
Outputs Figure2_score_composition_N322.{png,svg}, Figure3_timevarying_HR_N322.{png,svg}
"""
from pathlib import Path
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

PROJ = os.environ.get("UCSF_PROJECT_ROOT", str(Path(__file__).resolve().parents[2]))
DST = f"{PROJ}/radiomics_outputs/study_tables/reviewer_response"

ZE_COLOR = "#A81C22"
GL_COLOR = "#4A4A4A"
POINT = "#1F3864"
LINE = "#8FAADC"
THRESH = 0.80

FIXED10 = {"asl__original_glszm_ZoneEntropy", "asl__log-sigma-1-0-mm-3D_glszm_ZoneEntropy",
           "asl__log-sigma-2-0-mm-3D_glszm_ZoneEntropy", "asl__log-sigma-3-0-mm-3D_glszm_ZoneEntropy",
           "asl__wavelet-LHL_glszm_ZoneEntropy", "asl__wavelet-LLH_glszm_ZoneEntropy",
           "asl__log-sigma-1-0-mm-3D_glszm_GrayLevelNonUniformity",
           "asl__log-sigma-2-0-mm-3D_glszm_GrayLevelNonUniformity",
           "asl__log-sigma-3-0-mm-3D_glszm_GrayLevelNonUniformity",
           "asl__wavelet-LHL_glszm_GrayLevelNonUniformity"}


def pretty(col):
    raw = col.replace("asl__", "")
    fam = "ZoneEntropy" if raw.endswith("ZoneEntropy") else "GrayLevelNonUniformity"
    filt = raw.split("_glszm_")[0]
    if filt.startswith("log-sigma-"):
        sig = filt.replace("log-sigma-", "").replace("-mm-3D", "").replace("-", ".")
        lab = f"LoG σ={sig}mm"
    elif filt.startswith("wavelet-"):
        lab = f"Wavelet-{filt.split('-')[1]}"
    else:
        lab = "Original"
    return lab, fam


# ------------------------------------------------------------------ FIGURE 2
a = pd.read_csv(f"{DST}/oof_n322_selection_frequency_365.csv")[["feature", "sel_freq"]]
b = pd.read_csv(f"{DST}/oof_n322_selection_frequency_OS.csv")[["feature", "sel_freq"]]
df = a.rename(columns={"sel_freq": "sel_freq_365"}).merge(
    b.rename(columns={"sel_freq": "sel_freq_OS"}), on="feature", how="outer").fillna(0.0)
# the frequency files record only features selected at least once; reindex against the full
# 26-feature candidate family so never-selected candidates appear as zeros
FSL = f"{PROJ}/radiomics_outputs/study_tables/fsl_alps_sensitivity/ucsf_full_study_radiomics_clinical_fsl_alps.csv.gz"
fam = [c for c in pd.read_csv(FSL, nrows=0).columns
       if c.startswith("asl__") and (c.endswith("glszm_ZoneEntropy")
                                     or c.endswith("glszm_GrayLevelNonUniformity"))]
df = (df.set_index("feature").reindex(fam).fillna(0.0).rename_axis("feature").reset_index())
print(f"Figure 2 candidate family: {len(df)} features "
      f"({int((df[['sel_freq_365','sel_freq_OS']].max(axis=1) == 0).sum())} never selected)")
df["in_old_FIXED10"] = df["feature"].isin(FIXED10)
df[["filter_label", "family"]] = df["feature"].apply(lambda c: pd.Series(pretty(c)))
df["label"] = df["filter_label"] + "   " + df["family"]
order = df.sort_values("sel_freq_365", ascending=True).reset_index(drop=True)

fig, axes = plt.subplots(1, 2, figsize=(16.5, 9.6), sharey=True)
fig.suptitle("Composition and Selection Stability of the ASL Heterogeneity Score",
             fontsize=21, fontweight="bold", y=0.985)
fig.text(0.5, 0.943,
         "Top-10 features selected within each training fold from the 26-feature GLSZM family "
         "(20 repeats × 5 folds, N = 322)",
         ha="center", va="top", fontsize=13, color="#333333")

MARK_X = -0.045
for freq_col, title, ax in [("sel_freq_365", "A.  365-day early mortality endpoint  (primary)", axes[0]),
                            ("sel_freq_OS", "B.  Overall survival endpoint", axes[1])]:
    ypos = np.arange(len(order))
    colors = [ZE_COLOR if f == "ZoneEntropy" else GL_COLOR for f in order["family"]]
    ax.barh(ypos, order[freq_col], color=colors, height=0.72, zorder=3)
    ax.axvline(THRESH, color="black", linestyle="--", linewidth=1.6, zorder=4)
    for y, v in zip(ypos, order[freq_col]):
        ax.text(v + 0.02, y, f"{v:.2f}", va="center", fontsize=10.5, fontweight="bold", color="#111111")
    for y, inset in zip(ypos, order["in_old_FIXED10"]):
        if inset:
            ax.plot([MARK_X], [y], marker="o", markersize=6.5, color="#1F4E79", clip_on=False, zorder=5)
    ax.set_yticks(ypos)
    ax.set_yticklabels(order["label"], fontsize=10.5)
    ax.tick_params(axis="y", length=0, pad=22)
    ax.set_xlim(-0.075, 1.17)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylim(-0.9, len(order) - 0.1)
    ax.set_xlabel("Fold selection frequency", fontsize=12.5, fontweight="bold")
    ax.set_title(title, fontsize=14, fontweight="bold", pad=14)
    ax.grid(axis="x", color="#DDDDDD", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["left"].set_position(("data", 0))
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)

handles = [Patch(facecolor=ZE_COLOR, label="GLSZM ZoneEntropy (volume-robust)"),
           Patch(facecolor=GL_COLOR, label="GLSZM GrayLevelNonUniformity (volume-sensitive)"),
           Line2D([0], [0], marker="o", color="none", markerfacecolor="#1F4E79",
                  markeredgecolor="#1F4E79", markersize=7,
                  label="Member of the original hard-coded 10-feature set"),
           Line2D([0], [0], color="black", linestyle="--", linewidth=1.6,
                  label=f"Stability threshold = {THRESH:.2f}")]
fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=11.5, frameon=False,
           bbox_to_anchor=(0.5, 0.072))
fig.text(0.5, 0.005,
         "Score = unweighted mean of training-fold-standardized z-scores across the ten features "
         "selected in that fold.\nSelection frequency = fraction of the 100 training folds in which "
         "each candidate entered the top ten. Selection is endpoint-matched: each panel selects on "
         "its own endpoint;\nrows are ordered by panel A throughout so the two endpoints can be "
         "compared directly.",
         ha="center", va="bottom", fontsize=10.5, style="italic", color="#333333")
fig.subplots_adjust(left=0.235, right=0.985, top=0.885, bottom=0.20, wspace=0.44)
for ext in ["png", "svg"]:
    fig.savefig(f"{DST}/Figure2_score_composition_N322.{ext}", dpi=300, bbox_inches="tight",
                facecolor="white")
plt.close(fig)
n_in = int(((order.in_old_FIXED10) & (order.sel_freq_365 >= THRESH)).sum())
n_out = int(((~order.in_old_FIXED10) & (order.sel_freq_365 >= THRESH)).sum())
print(f"Figure 2 saved. 365-day endpoint: {n_in} of the original 10 reach >={THRESH}; "
      f"{n_out} features outside the original 10 also reach >={THRESH}")

# ------------------------------------------------------------------ FIGURE 3
tv = pd.read_csv(f"{DST}/oof_n322_timevarying.csv")
d = tv[tv["method"].eq("episode_split")].reset_index(drop=True)
d["xlabel"] = d["window"].map({"0-180 d": "0–180", "180-365 d": "180–365", ">365 d": "365+"})
x = np.arange(len(d))
hr, lo, hi = d["hr"].to_numpy(), d["lo"].to_numpy(), d["hi"].to_numpy()

fig, ax = plt.subplots(figsize=(11.6, 8.0))
fig.suptitle("Hazard ratio for ASL heterogeneity by follow-up time window",
             fontsize=19, fontweight="bold", y=0.985)
fig.text(0.5, 0.925,
         "IDH-wildtype WHO grade 4 glioblastoma (N = 322); episode-split (counting-process) Cox model;\n"
         "HR per 1-SD increase in the leakage-free out-of-fold ASL heterogeneity score; "
         "adjusted for tumor volume, age, sex, and extent of resection.",
         ha="center", va="top", fontsize=11.5, color="#333333")
ax.plot(x, hr, color=LINE, linewidth=2.4, zorder=2)
ax.errorbar(x, hr, yerr=[hr - lo, hi - hr], fmt="o", markersize=13, color=POINT,
            ecolor=POINT, elinewidth=2.2, capsize=9, capthick=2.2, zorder=3)
ax.axhline(1.0, color="black", linestyle="--", linewidth=1.5, zorder=1)
ax.text(len(d) - 0.44, 1.0, "  No association (HR = 1)", va="center", ha="left",
        fontsize=11, style="italic", color="#333333")
for xi, h, l, u in zip(x, hr, lo, hi):
    # labels sit above the interval, except when the estimate is below the null line, where they
    # would collide with the HR=1 reference; there they go underneath instead
    if h >= 1.0:
        ax.text(xi, u + 0.055, f"HR {h:.2f}", ha="center", fontsize=14, fontweight="bold")
        ax.text(xi, u + 0.018, f"({l:.2f}–{u:.2f})", ha="center", fontsize=12.5)
    else:
        ax.text(xi, l - 0.075, f"HR {h:.2f}", ha="center", va="top", fontsize=14, fontweight="bold")
        ax.text(xi, l - 0.115, f"({l:.2f}–{u:.2f})", ha="center", va="top", fontsize=12.5)
ymin = 0.10
for xi, n in zip(x, d["events"]):
    ax.text(xi, ymin + 0.035, f"{int(n)} events", ha="center", fontsize=11, color="#222222")
ax.set_xticks(x); ax.set_xticklabels(d["xlabel"], fontsize=15)
ax.set_xlim(-0.55, len(d) - 0.45)
ax.set_ylim(ymin, max(hi) + 0.22)
ax.set_xlabel("Follow-up time window (days from imaging)", fontsize=14, fontweight="bold", labelpad=14)
ax.set_ylabel("Hazard ratio for ASL heterogeneity score\n(per 1-SD increase, 95% CI)",
              fontsize=13.5, fontweight="bold", labelpad=12)
ax.grid(axis="y", color="#EEEEEE", linewidth=0.9)
ax.set_axisbelow(True)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)
fig.tight_layout(rect=[0, 0, 1, 0.865])
for ext in ["png", "svg"]:
    fig.savefig(f"{DST}/Figure3_timevarying_HR_N322.{ext}", dpi=300, bbox_inches="tight",
                facecolor="white")
print("Figure 3 saved.")
for _, r in d.iterrows():
    print(f"   {r['window']:11s} events={int(r['events']):3d}  HR {r['hr']:.2f} "
          f"({r['lo']:.2f}-{r['hi']:.2f}) p={r['p']:.3g}")
