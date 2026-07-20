#!/usr/bin/env python3
"""
TABLE S7 recomputed under the leakage-free out-of-fold pipeline.

WHY
===
Table S7 compares the standard preprocessing pipeline against a coarse-resolution (~3 mm) and a
non-normalized (absolute CBF) re-extraction. As submitted, all three rows came from the legacy
pipeline (globally hard-coded FIXED10 + full-cohort z-scoring). After the leakage-free correction
the standard row was updated but the coarse and non-normalized rows were not, leaving a table whose
rows were produced by two different methods. The submitted coarse row was also internally
inconsistent: HR 2.22 with 95% CI 1.25–3.87 implies p≈0.006, not the reported p=0.045.

This script runs the identical leakage-free procedure (per-fold selection of the top 10 of the
26-feature GLSZM family, per-fold median imputation and standardization, 20 repeats x 5 folds) on
all three feature sets, so every row of Table S7 is produced the same way.

COHORT — the coarse-resampled and non-normalized features were re-extracted only for the 107
patients of the earlier Python-pipeline cohort, so Table S7 is reported on that subset. It is a
preprocessing sensitivity analysis and is NOT directly comparable with the N=322 primary estimates.

OUTPUT  oof_corrected_table_S7.csv
"""
from pathlib import Path
import os
import warnings; warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from scipy import optimize, stats
from sklearn.model_selection import StratifiedKFold
from lifelines import CoxPHFitter

PROJ = os.environ.get("UCSF_PROJECT_ROOT", str(Path(__file__).resolve().parents[2]))
FSL = f"{PROJ}/radiomics_outputs/study_tables/fsl_alps_sensitivity/ucsf_full_study_radiomics_clinical_fsl_alps.csv.gz"
DST = f"{PROJ}/radiomics_outputs/study_tables/reviewer_response"
TIME = "clinical_OS"; EV = "clinical_1-dead 0-alive"; VOLCOL = "asl__original_shape_MeshVolume"
N_SEEDS = 20; N_SPLITS = 5; TOP_K = 10


def _cox_absz(t, e, x):
    m = np.isfinite(x) & (t > 0)
    x, tt, ee = x[m], t[m], e[m].astype(int)
    if x.std() <= 1e-12 or ee.sum() == 0:
        return 0.0
    x = (x - x.mean()) / x.std()
    o = np.argsort(-tt); x, ee = x[o], ee[o]

    def nll(b):
        eta = np.clip(x * b[0], -50, 50); ex = np.exp(eta)
        r0 = np.cumsum(ex); rx = np.cumsum(ex * x)
        em = ee == 1
        ll = eta[em].sum() - np.log(r0[em]).sum()
        g = x[em].sum() - (rx[em] / r0[em]).sum()
        return -ll + 0.5e-6 * b[0] ** 2, np.array([-g + 1e-6 * b[0]])

    r = optimize.minimize(lambda b: nll(b)[0], np.zeros(1), jac=lambda b: nll(b)[1],
                          method="BFGS", options={"maxiter": 200, "gtol": 1e-5})
    se = float(np.sqrt(np.diag(np.asarray(r.hess_inv)))[0])
    return abs(float(r.x[0]) / se) if se > 0 else 0.0


coarse = pd.read_csv(f"{DST}/section7_coarse3mm_family.csv")
nonorm = pd.read_csv(f"{DST}/section7_nonorm_family.csv")
fam = [c for c in coarse.columns if "glszm" in c]

meta = ["sample_id", "clinical_IDH", "clinical_WHO CNS Grade", "clinical_EOR",
        "clinical_Age at MRI", "clinical_Sex", "clinical_MGMT status", TIME, EV, VOLCOL]
clin = pd.read_csv(FSL, usecols=sorted(set(meta) | set(fam)), low_memory=False)
for cc in ["clinical_WHO CNS Grade", TIME, EV, VOLCOL]:
    clin[cc] = pd.to_numeric(clin[cc], errors="coerce")

ids = set(coarse["sample_id"])
c = clin[clin["sample_id"].isin(ids)].copy().reset_index(drop=True)
t = pd.to_numeric(c[TIME]); e = pd.to_numeric(c[EV]).astype(int)
t365 = np.minimum(t, 365); e365 = ((e == 1) & (t < 365)).astype(int)
print(f"Table S7 cohort N={len(c)}  deaths={int(e.sum())}  365-day events={int(e365.sum())}")


def z(v):
    v = np.asarray(v, float); s = v.std(ddof=0); return (v - v.mean()) / (s if s > 0 else 1.0)


def zs(s):
    v = pd.to_numeric(s, errors="coerce"); return z(v.fillna(v.median()))


base = pd.DataFrame({
    "age_z": zs(c["clinical_Age at MRI"]),
    "sex_male": c["clinical_Sex"].astype(str).str.upper().eq("M").astype(float),
    "mgmt_positive": c["clinical_MGMT status"].astype(str).str.lower().eq("positive").astype(float),
    "mgmt_unknown": (~c["clinical_MGMT status"].astype(str).str.lower()
                     .isin(["positive", "negative"])).astype(float),
    "eor_gtr": c["clinical_EOR"].astype(str).str.upper().eq("GTR").astype(float)})
lv = np.log1p(pd.to_numeric(c[VOLCOL], errors="coerce")); lv = lv.fillna(lv.median())
covars_vol = base.assign(log_tumor_volume=z(lv))


def build_F(source):
    if source is None:
        return {col: pd.to_numeric(c[col], errors="coerce").to_numpy(float) for col in fam}
    m = c[["sample_id"]].merge(source, on="sample_id", how="left")
    return {col: pd.to_numeric(m[col], errors="coerce").to_numpy(float) for col in fam}


def oof_score(F, dur, evt):
    n = len(c); acc = np.zeros(n); cnt = np.zeros(n)
    tv, ev = np.asarray(dur, float), np.asarray(evt, int)
    for seed in range(N_SEEDS):
        for tr, te in StratifiedKFold(N_SPLITS, shuffle=True, random_state=seed).split(np.zeros(n), ev):
            zsc = {col: _cox_absz(tv[tr], ev[tr],
                                  np.where(np.isfinite(F[col][tr]), F[col][tr],
                                           np.nanmedian(F[col][tr]))) for col in fam}
            sel = sorted(fam, key=lambda k: zsc[k], reverse=True)[:TOP_K]
            cols = []
            for col in sel:
                trv = F[col][tr]; med = np.nanmedian(trv)
                trf = np.where(np.isfinite(trv), trv, med)
                mu, sd = trf.mean(), trf.std(ddof=0); sd = sd if sd > 0 else 1.0
                tev = F[col][te]
                cols.append((np.where(np.isfinite(tev), tev, med) - mu) / sd)
            acc[te] += np.mean(np.vstack(cols), axis=0); cnt[te] += 1
    return acc / np.maximum(cnt, 1)


def insample_score(F, dur, evt):
    tv, ev = np.asarray(dur, float), np.asarray(evt, int)
    vals, zsc = {}, {}
    for col in fam:
        v = F[col].copy(); med = np.nanmedian(v)
        v = np.where(np.isfinite(v), v, med); vals[col] = v
        zsc[col] = _cox_absz(tv, ev, v)
    sel = sorted(fam, key=lambda k: zsc[k], reverse=True)[:TOP_K]
    return np.mean(np.vstack([z(vals[col]) for col in sel]), axis=0)


def fit(d, dur, evt):
    cph = CoxPHFitter().fit(d.assign(T=np.asarray(dur, float), E=np.asarray(evt, int)), "T", "E")
    s = cph.summary.loc["score"]
    return (float(s["exp(coef)"]), float(s["exp(coef) lower 95%"]),
            float(s["exp(coef) upper 95%"]), float(s["p"]))


def fmt(v):
    return (f"{v[0]:.2f} ({v[1]:.2f}–{v[2]:.2f}), p={v[3]:.3f}" if v[3] >= 0.001
            else f"{v[0]:.2f} ({v[1]:.2f}–{v[2]:.2f}), p<0.001")


std_oof = None
rows = []
for name, src in [("Standard pipeline (1mm, z-scored)", None),
                  ("Coarse resolution (~3mm surrogate)", coarse),
                  ("Non-normalized (absolute CBF)", nonorm)]:
    F = build_F(src)
    sc_o = oof_score(F, t365, e365)
    sc_i = insample_score(F, t365, e365)
    if std_oof is None:
        std_oof = sc_o
        corr = "— (reference)"
    else:
        corr = f"r={np.corrcoef(sc_o, std_oof)[0,1]:.2f}"
    d_i = fit(base.assign(score=z(sc_i)), t365, e365)
    d_o = fit(base.assign(score=z(sc_o)), t365, e365)
    d_v = fit(covars_vol.assign(score=z(sc_o)), t365, e365)
    print(f"\n  {name}")
    print(f"     score correlation with standard : {corr}")
    print(f"     in-sample 365-day HR           : {fmt(d_i)}")
    print(f"     OOF 365-day HR                 : {fmt(d_o)}")
    print(f"     volume-adjusted 365-day HR     : {fmt(d_v)}")
    rows.append(dict(analysis=name, score_standard_correlation=corr,
                     in_sample_365=fmt(d_i), oof_365=fmt(d_o), volume_adjusted_365=fmt(d_v)))
pd.DataFrame(rows).to_csv(f"{DST}/oof_corrected_table_S7.csv", index=False)
print("\nSaved oof_corrected_table_S7.csv")
