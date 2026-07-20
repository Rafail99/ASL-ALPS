#!/usr/bin/env python3
"""
FIGURE 3 (corrected) — Hazard ratio for ASL heterogeneity by follow-up time window.

Regenerated on the leakage-free out-of-fold score. The submitted figure used the legacy
full-cohort-standardized score and showed 2.41 / 1.51 / 1.07; the corrected episode-split
(counting-process) model gives 2.06 / 1.55 / 0.86, so the >365-day window now sits below the
null line rather than just above it.

Input : oof_corrected_timevarying_hr.csv  (from oof_leakage_free_survival.py)
Output: Figure3_timevarying_HR_corrected.{png,svg}
"""
from pathlib import Path
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJ = os.environ.get("UCSF_PROJECT_ROOT", str(Path(__file__).resolve().parents[2]))
DST = f"{PROJ}/radiomics_outputs/study_tables/reviewer_response"

POINT = "#1F3864"      # dark navy, as in the submitted figure
LINE = "#8FAADC"       # light blue connector

tv = pd.read_csv(f"{DST}/oof_corrected_timevarying_hr.csv")
d = tv[tv["method"].eq("episode_split")].reset_index(drop=True)
LABELS = {"0-180 d": "0–180", "180-365 d": "180–365", ">365 d": "365+"}
d["xlabel"] = d["window"].map(LABELS)

x = np.arange(len(d))
hr, lo, hi = d["hr"].to_numpy(), d["lo"].to_numpy(), d["hi"].to_numpy()

fig, ax = plt.subplots(figsize=(11.6, 8.0))
fig.suptitle("Hazard ratio for ASL heterogeneity by follow-up time window",
             fontsize=19, fontweight="bold", y=0.985)
fig.text(0.5, 0.925,
         "IDH-wildtype WHO grade 4 glioblastoma (N = 110); episode-split (counting-process) Cox model;\n"
         "HR per 1-SD increase in the leakage-free out-of-fold ASL heterogeneity score; "
         "adjusted for tumor volume, age, sex, and extent of resection.",
         ha="center", va="top", fontsize=11.5, color="#333333")

ax.plot(x, hr, color=LINE, linewidth=2.4, zorder=2)
ax.errorbar(x, hr, yerr=[hr - lo, hi - hr], fmt="o", markersize=13, color=POINT,
            ecolor=POINT, elinewidth=2.2, capsize=9, capthick=2.2, zorder=3)
ax.axhline(1.0, color="black", linestyle="--", linewidth=1.5, zorder=1)
ax.text(len(d) - 0.44, 1.0, "  No association (HR = 1)", va="center", ha="left",
        fontsize=11, style="italic", color="#333333")

for xi, h, l, u, p in zip(x, hr, lo, hi, d["p"]):
    ax.text(xi, u + 0.13, f"HR {h:.2f}", ha="center", fontsize=14, fontweight="bold")
    ax.text(xi, u + 0.04, f"({l:.2f}–{u:.2f})", ha="center", fontsize=12.5)

ymin = 0.3
for xi, n in zip(x, d["events"]):
    ax.text(xi, ymin + 0.06, f"{int(n)} events", ha="center", fontsize=11, color="#222222")

ax.set_xticks(x)
ax.set_xticklabels(d["xlabel"], fontsize=15)
ax.set_xlim(-0.55, len(d) - 0.45)
ax.set_ylim(ymin, max(hi) + 0.42)
ax.set_xlabel("Follow-up time window (days from imaging)", fontsize=14, fontweight="bold", labelpad=14)
ax.set_ylabel("Hazard ratio for ASL heterogeneity score\n(per 1-SD increase, 95% CI)",
              fontsize=13.5, fontweight="bold", labelpad=12)
ax.grid(axis="y", color="#EEEEEE", linewidth=0.9)
ax.set_axisbelow(True)
for s in ["top", "right"]:
    ax.spines[s].set_visible(False)

fig.tight_layout(rect=[0, 0, 1, 0.865])
for ext in ["png", "svg"]:
    fig.savefig(f"{DST}/Figure3_timevarying_HR_corrected.{ext}", dpi=300,
                bbox_inches="tight", facecolor="white")
print("Saved Figure3_timevarying_HR_corrected.png / .svg")
for _, r in d.iterrows():
    print(f"   {r['window']:11s} events={int(r['events']):3d}  "
          f"HR {r['hr']:.2f} ({r['lo']:.2f}-{r['hi']:.2f}) p={r['p']:.3g}")
