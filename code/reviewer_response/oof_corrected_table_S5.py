#!/usr/bin/env python3
"""
Corrected Table S5 — Schoenfeld PH + non-linearity LRT, all fitted on the LEAKAGE-FREE OOF score.

WHY THIS FILE EXISTS
====================
The legacy s5_ph.py tested PH on a score built from the globally hard-coded FIXED10 set with
FULL-COHORT z-scoring. oof_leakage_free_survival.py corrected that, but only for the PRIMARY
volume-adjusted model (score + age + sex + MGMT x2 + EOR + log tumour volume).

Table S5 as submitted uses a DIFFERENT covariate set: score + age + sex + MGMT x2 + EOR +
low-ALPS, with NO volume term, plus an interaction-model variant. Those rows therefore had no
corrected counterpart and the corrected p-values could not be pasted into the table like-for-like.

This script closes that gap. It reads the OOF scores produced by oof_leakage_free_survival.py
(oof_corrected_scores_per_patient.csv) and re-runs every Table S5 model on them:

  MODEL 1  PRIMARY (volume-adjusted)  score + age + sex + MGMT x2 + EOR + log_tumor_volume
  MODEL 2  SECONDARY (low-ALPS)       score + age + sex + MGMT x2 + EOR + low_alps_z
  MODEL 3  INTERACTION                MODEL 2 + score x low_alps_z

each over full follow-up and within the 365-day administratively censored window, plus the
quadratic-term non-linearity LRT for age and the score.

Endpoint matching follows the corrected pipeline: full-follow-up models use the OS-selected OOF
score, 365-day models use the 365-day-selected OOF score.

OUTPUT
  oof_corrected_table_S5_full.csv    every model x window x covariate, tidy
  oof_corrected_table_S5_render.csv  laid out in submitted-Table-S5 row order, ready to paste
"""
from pathlib import Path
import os
import warnings; warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from scipy import stats
from lifelines import CoxPHFitter
from lifelines.statistics import proportional_hazard_test

PROJ = os.environ.get("UCSF_PROJECT_ROOT", str(Path(__file__).resolve().parents[2]))
FSL = f"{PROJ}/radiomics_outputs/study_tables/fsl_alps_sensitivity/ucsf_full_study_radiomics_clinical_fsl_alps.csv.gz"
DST = f"{PROJ}/radiomics_outputs/study_tables/reviewer_response"
SCORES = f"{DST}/oof_corrected_scores_per_patient.csv"
TIME = "clinical_OS"; EV = "clinical_1-dead 0-alive"
VOLCOL = "asl__original_shape_MeshVolume"
PEN = 0.05   # same penalizer as the legacy s5_ph.py, for comparability

use = ["sample_id", "alps_status", "alps", "clinical_IDH", "clinical_WHO CNS Grade", "clinical_EOR",
       "clinical_Age at MRI", "clinical_Sex", "clinical_MGMT status", TIME, EV, VOLCOL]
df = pd.read_csv(FSL, usecols=use, low_memory=False)
for cc in ["clinical_WHO CNS Grade", TIME, EV, "alps", VOLCOL]:
    df[cc] = pd.to_numeric(df[cc], errors="coerce")
idh = df["clinical_IDH"].astype(str).str.lower().eq("wildtype") & df["clinical_WHO CNS Grade"].eq(4)
av = df["alps_status"].eq("success") & df["alps"].notna()
osv = df[TIME].notna() & df[EV].isin([0, 1])
eor = df["clinical_EOR"].astype(str).str.upper()
c = df.loc[idh & av & osv & eor.isin(["GTR", "STR"])].copy().reset_index(drop=True)

# ---- attach the leakage-free OOF scores (endpoint-matched), by sample_id
sc = pd.read_csv(SCORES)
c = c.merge(sc[["sample_id", "oof_score_OS", "oof_score_365"]], on="sample_id", how="left")
assert c["oof_score_OS"].notna().all() and c["oof_score_365"].notna().all(), "OOF score merge failed"

t = pd.to_numeric(c[TIME]); e = pd.to_numeric(c[EV]).astype(int)
t365 = np.minimum(t, 365); e365 = ((e == 1) & (t < 365)).astype(int)


def z(v):
    v = np.asarray(v, float); sd = v.std(ddof=0)
    return (v - v.mean()) / (sd if sd > 0 else 1.0)


def zs(s):
    v = pd.to_numeric(s, errors="coerce"); v = v.fillna(v.median())
    return z(v)


base = pd.DataFrame({
    "age_z": zs(c["clinical Age at MRI"] if "clinical Age at MRI" in c else c["clinical_Age at MRI"]),
    "sex_male": c["clinical_Sex"].astype(str).str.upper().eq("M").astype(float),
    "mgmt_positive": c["clinical_MGMT status"].astype(str).str.lower().eq("positive").astype(float),
    "mgmt_unknown": (~c["clinical_MGMT status"].astype(str).str.lower()
                     .isin(["positive", "negative"])).astype(float),
    "eor_gtr": c["clinical_EOR"].astype(str).str.upper().eq("GTR").astype(float),
})
logvol = np.log1p(pd.to_numeric(c[VOLCOL], errors="coerce")); logvol = logvol.fillna(logvol.median())
low_alps = -zs(c["alps"])          # reverse-coded: higher = more adverse, as in the manuscript

print(f"N={len(c)}  overall events={int(e.sum())}  365-day events={int(e365.sum())}")

WINDOWS = [("full follow-up", "oof_score_OS", t, e),
           ("365-day window", "oof_score_365", t365, e365)]


def build(model, score_col):
    """Covariate frame for a given model, using the endpoint-matched OOF score."""
    s = z(c[score_col])
    d = base.assign(score=s)
    if model == "primary_volume_adjusted":
        return d.assign(log_tumor_volume=z(logvol))
    if model == "secondary_low_alps":
        return d.assign(low_alps_z=low_alps)
    if model == "interaction":
        return d.assign(low_alps_z=low_alps, het_x_lowalps=s * low_alps)
    raise ValueError(model)


rows = []
for model in ["primary_volume_adjusted", "secondary_low_alps", "interaction"]:
    for wname, score_col, dur, evt in WINDOWS:
        d = build(model, score_col).assign(T=np.asarray(dur, float), E=np.asarray(evt, int))
        cph = CoxPHFitter(penalizer=PEN).fit(d, "T", "E")
        res = proportional_hazard_test(cph, d, time_transform="rank").summary
        chi = float(res["test_statistic"].sum()); dfree = len(res)
        gp = float(stats.chi2.sf(chi, dfree))
        print(f"\n--- {model} | {wname} ---")
        for k in res.index:
            p = float(res.loc[k, "p"])
            print(f"   p[{k:16s}] = {p:.3f}")
            rows.append(dict(model=model, window=wname, covariate=k, schoenfeld_p=p))
        print(f"   GLOBAL chi2={chi:.2f} df={dfree} p={gp:.3f}")
        rows.append(dict(model=model, window=wname, covariate="GLOBAL",
                         schoenfeld_p=gp, chi2=chi, df=dfree))

# ---- non-linearity LRT (quadratic vs linear), primary volume-adjusted model, full follow-up
print("\n=== NON-LINEARITY (quadratic-term LRT vs linear; primary model, full follow-up) ===")
lin = build("primary_volume_adjusted", "oof_score_OS")


def loglik(d):
    return CoxPHFitter(penalizer=0.0).fit(
        d.assign(T=t.values, E=e.values), "T", "E").log_likelihood_


for var in ["age_z", "score"]:
    ll0 = loglik(lin)
    ll1 = loglik(lin.assign(**{f"{var}_sq": lin[var] ** 2}))
    lr = 2 * (ll1 - ll0); p = float(stats.chi2.sf(lr, 1))
    print(f"   {var:8s}: LRT chi2={lr:.3f}, p={p:.3f} -> {'linear OK' if p > 0.05 else 'NON-LINEAR'}")
    rows.append(dict(model="nonlinearity_LRT", window="full follow-up", covariate=var,
                     chi2=lr, schoenfeld_p=p))

# ---- Table S3 hazard ratios on the corrected OOF score (unadjusted, volume-adjusted,
#      low-ALPS and interaction), so Table S3 can be replaced like-for-like
print("\n=== TABLE S3 hazard ratios on the corrected OOF score (overall survival) ===")
s3 = []
S3_MODELS = [
    ("Overall survival, unadjusted", base.assign(score=z(c["oof_score_OS"])), "score"),
    ("Overall survival, volume-adjusted",
     base.assign(score=z(c["oof_score_OS"]), log_tumor_volume=z(logvol)), "score"),
    ("Overall survival (interaction model)",
     base.assign(score=z(c["oof_score_OS"]), low_alps_z=low_alps,
                 het_x_lowalps=z(c["oof_score_OS"]) * low_alps), "low_alps_z"),
    ("Overall survival (interaction model)",
     base.assign(score=z(c["oof_score_OS"]), low_alps_z=low_alps,
                 het_x_lowalps=z(c["oof_score_OS"]) * low_alps), "het_x_lowalps"),
]
for label, d, term in S3_MODELS:
    cph = CoxPHFitter().fit(d.assign(T=t.values, E=e.values), "T", "E")
    s = cph.summary.loc[term]
    hr, lo, hi, p = (float(s["exp(coef)"]), float(s["exp(coef) lower 95%"]),
                     float(s["exp(coef) upper 95%"]), float(s["p"]))
    print(f"   {label:38s} {term:14s} HR {hr:.2f} ({lo:.2f}-{hi:.2f}) p={p:.3f}")
    s3.append(dict(analysis=label, predictor=term, hr=hr, lo=lo, hi=hi, p=p,
                   n=len(c), events=int(e.sum())))
pd.DataFrame(s3).to_csv(f"{DST}/oof_corrected_table_S3.csv", index=False)

out = pd.DataFrame(rows)
out.to_csv(f"{DST}/oof_corrected_table_S5_full.csv", index=False)

# ---- render in the submitted Table S5 row order, ready to paste
LBL = {"score": "ASL heterogeneity score", "age_z": "Age at MRI", "sex_male": "Sex",
       "mgmt_positive": "MGMT positive", "mgmt_unknown": "MGMT unknown/indeterminate",
       "eor_gtr": "Extent of resection (GTR)", "low_alps_z": "Low-ALPS score (bilateral)",
       "log_tumor_volume": "Log tumor volume", "het_x_lowalps": "Heterogeneity x low-ALPS interaction",
       "GLOBAL": "Global test"}


def get(model, window, cov):
    r = out[(out.model == model) & (out.window == window) & (out.covariate == cov)]
    return round(float(r.iloc[0]["schoenfeld_p"]), 3) if len(r) else ""


render = []
for cov in ["score", "age_z", "sex_male", "mgmt_positive", "mgmt_unknown", "eor_gtr",
            "log_tumor_volume", "low_alps_z", "het_x_lowalps", "GLOBAL"]:
    render.append({
        "Covariate": LBL[cov],
        "Primary volume-adjusted (overall)": get("primary_volume_adjusted", "full follow-up", cov),
        "Primary volume-adjusted (365-day)": get("primary_volume_adjusted", "365-day window", cov),
        "Secondary low-ALPS (overall)": get("secondary_low_alps", "full follow-up", cov),
        "Secondary low-ALPS (365-day)": get("secondary_low_alps", "365-day window", cov),
        "Interaction (overall)": get("interaction", "full follow-up", cov),
        "Interaction (365-day)": get("interaction", "365-day window", cov),
    })
pd.DataFrame(render).to_csv(f"{DST}/oof_corrected_table_S5_render.csv", index=False)
print("\nSaved oof_corrected_table_S5_full.csv and oof_corrected_table_S5_render.csv")
