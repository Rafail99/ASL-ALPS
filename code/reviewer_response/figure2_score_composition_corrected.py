#!/usr/bin/env python3
"""
FIGURE 2 (corrected) — Composition and selection stability of the ASL heterogeneity score.

WHY REGENERATED
===============
The submitted Figure 2 plotted only the 10 hard-coded features and described the score as a
"fixed a priori set of 10". Under the corrected leakage-free pipeline the score is the top-10
selected WITHIN EACH TRAINING FOLD from the 26-feature GLSZM ZoneEntropy/GrayLevelNonUniformity
family, so the composition varies by fold and by endpoint.

Plotting only the original 10 also concealed that three features outside that set are selected
more often than four features inside it (wavelet-LLH GLNU 0.97, wavelet-LHH GLNU 0.89,
wavelet-HHL GLNU 0.84 on the OS endpoint). This version plots ALL 26 candidates for both
endpoints and marks which were in the original fixed set.

Input : oof_corrected_selection_frequency.csv  (from oof_leakage_free_survival.py)
Output: Figure2_score_composition_corrected.{png,svg}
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

ZE_COLOR = "#A81C22"      # GLSZM ZoneEntropy (volume-robust)
GL_COLOR = "#4A4A4A"      # GLSZM GrayLevelNonUniformity (volume-sensitive)
THRESH = 0.80

df = pd.read_csv(f"{DST}/oof_corrected_selection_frequency.csv")


def pretty(col):
    raw = col.replace("asl__", "")
    fam = "ZoneEntropy" if raw.endswith("ZoneEntropy") else "GrayLevelNonUniformity"
    filt = raw.split("_glszm_")[0]
    if filt.startswith("log-sigma-"):
        sig = filt.replace("log-sigma-", "").replace("-mm-3D", "").replace("-", ".")
        label = f"LoG σ={sig}mm"
    elif filt.startswith("wavelet-"):
        label = f"Wavelet-{filt.split('-')[1]}"
    else:
        label = "Original"
    return label, fam


df[["filter_label", "family"]] = df["feature"].apply(lambda c: pd.Series(pretty(c)))
df["label"] = df["filter_label"] + "   " + df["family"]

fig, axes = plt.subplots(1, 2, figsize=(16.5, 9.6), sharey=True)
fig.suptitle("Composition and Selection Stability of the ASL Heterogeneity Score",
             fontsize=21, fontweight="bold", y=0.985)
fig.text(0.5, 0.943,
         "Top-10 features selected within each training fold from the 26-feature GLSZM family "
         "(20 repeats × 5 folds, N = 110)",
         ha="center", va="top", fontsize=13, color="#333333")

PANELS = [("sel_freq_365", "A.  365-day early mortality endpoint  (primary)", axes[0]),
          ("sel_freq_OS", "B.  Overall survival endpoint", axes[1])]

# shared row order (by the primary endpoint) so the two panels are directly comparable
order = df.sort_values("sel_freq_365", ascending=True).reset_index(drop=True)
MARK_X = -0.045

for freq_col, title, ax in PANELS:
    d = order
    ypos = np.arange(len(d))
    colors = [ZE_COLOR if f == "ZoneEntropy" else GL_COLOR for f in d["family"]]
    ax.barh(ypos, d[freq_col], color=colors, height=0.72, zorder=3)
    ax.axvline(THRESH, color="black", linestyle="--", linewidth=1.6, zorder=4)
    for y, v in zip(ypos, d[freq_col]):
        ax.text(v + 0.02, y, f"{v:.2f}", va="center", fontsize=10.5,
                fontweight="bold", color="#111111")
    # membership marker for the original hard-coded 10-feature set, in its own gutter
    for y, inset in zip(ypos, d["in_old_FIXED10"]):
        if inset:
            ax.plot([MARK_X], [y], marker="o", markersize=6.5, color="#1F4E79",
                    clip_on=False, zorder=5)
    ax.set_yticks(ypos)
    ax.set_yticklabels(d["label"], fontsize=10.5)
    ax.tick_params(axis="y", length=0, pad=22)   # clear the membership-marker gutter
    ax.set_xlim(-0.075, 1.17)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_ylim(-0.9, len(d) - 0.1)
    ax.set_xlabel("Fold selection frequency", fontsize=12.5, fontweight="bold")
    ax.set_title(title, fontsize=14, fontweight="bold", pad=14)
    ax.grid(axis="x", color="#DDDDDD", linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["left"].set_position(("data", 0))
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)

handles = [
    Patch(facecolor=ZE_COLOR, label="GLSZM ZoneEntropy (volume-robust)"),
    Patch(facecolor=GL_COLOR, label="GLSZM GrayLevelNonUniformity (volume-sensitive)"),
    Line2D([0], [0], marker="o", color="none", markerfacecolor="#1F4E79",
           markeredgecolor="#1F4E79", markersize=7,
           label="Member of the original hard-coded 10-feature set"),
    Line2D([0], [0], color="black", linestyle="--", linewidth=1.6,
           label=f"Stability threshold = {THRESH:.2f}"),
]
fig.legend(handles=handles, loc="lower center", ncol=2, fontsize=11.5,
           frameon=False, bbox_to_anchor=(0.5, 0.072))

fig.text(0.5, 0.005,
         "Score = unweighted mean of training-fold-standardized z-scores across the ten features "
         "selected in that fold.\nSelection frequency = fraction of the 100 training folds in which "
         "each candidate entered the top ten. Selection is endpoint-matched: each panel selects on "
         "its own endpoint;\nrows are ordered by panel A throughout so the two endpoints can be "
         "compared directly.",
         ha="center", va="bottom", fontsize=10.5, style="italic", color="#333333")

fig.subplots_adjust(left=0.235, right=0.985, top=0.885, bottom=0.20, wspace=0.44)
for ext in ["png", "svg"]:
    fig.savefig(f"{DST}/Figure2_score_composition_corrected.{ext}", dpi=300,
                bbox_inches="tight", facecolor="white")
print("Saved Figure2_score_composition_corrected.png / .svg")

n_old_stable = int(((order["in_old_FIXED10"]) & (order["sel_freq_OS"] >= THRESH)).sum())
n_new_stable = int(((~order["in_old_FIXED10"]) & (order["sel_freq_OS"] >= THRESH)).sum())
print(f"OS endpoint: {n_old_stable} of the original 10 reach >={THRESH}; "
      f"{n_new_stable} features OUTSIDE the original 10 also reach >={THRESH}")
