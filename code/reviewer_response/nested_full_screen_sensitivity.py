#!/usr/bin/env python3
"""
FULLY NESTED sensitivity analysis: screen ALL non-shape ASL radiomic features inside each fold.

WHY
===
oof_leakage_free_survival.py performs selection/imputation/standardization inside training folds,
but it draws candidates from a pre-specified 26-feature glszm family (ZoneEntropy /
GrayLevelNonUniformity). That family's provenance is outcome-informed - it came from earlier
classifier/explainability work on overlapping patients - so the procedure is leakage-free only
CONDITIONAL on the family. A reviewer can legitimately ask what happens when the family itself is
chosen inside the folds.

This script answers that: within every training fold, ALL non-shape asl__ features (~1209) are
ranked by univariate training-fold Cox |z| and the top-10 are selected; imputation and
standardization remain training-fold only. Nothing about the candidate pool is decided on the full
cohort. This is the strictest form of the analysis and the honest upper bound on how much the
pre-specified family was helping.

Fewer repeats (5 seeds) than the main script, because this fits ~1209 x 25 univariate Cox models.
"""
from pathlib import Path
import os
import warnings; warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from collections import Counter
from scipy import optimize, stats
from sklearn.model_selection import StratifiedKFold
from lifelines import CoxPHFitter

PROJ = os.environ.get("UCSF_PROJECT_ROOT", str(Path(__file__).resolve().parents[2]))
FSL = f"{PROJ}/radiomics_outputs/study_tables/fsl_alps_sensitivity/ucsf_full_study_radiomics_clinical_fsl_alps.csv.gz"
DST = f"{PROJ}/radiomics_outputs/study_tables/reviewer_response"
TIME = "clinical_OS"; EV = "clinical_1-dead 0-alive"
VOLCOL = "asl__original_shape_MeshVolume"
N_SEEDS = 5; N_SPLITS = 5; TOP_K = 10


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


allcols = pd.read_csv(FSL, nrows=0).columns.tolist()
# all ASL radiomic features EXCLUDING the shape family (shape is the tumour-size block we adjust for)
asl_feats = [c for c in allcols if c.startswith("asl__") and "_shape_" not in c]
meta = ["sample_id", "alps_status", "alps", "clinical_IDH", "clinical_WHO CNS Grade", "clinical_EOR",
        "clinical_Age at MRI", "clinical_Sex", "clinical_MGMT status", TIME, EV, VOLCOL]
df = pd.read_csv(FSL, usecols=meta + asl_feats, low_memory=False)
for cc in ["clinical_WHO CNS Grade", TIME, EV, "alps", VOLCOL]:
    df[cc] = pd.to_numeric(df[cc], errors="coerce")
idh = df["clinical_IDH"].astype(str).str.lower().eq("wildtype") & df["clinical_WHO CNS Grade"].eq(4)
av = df["alps_status"].eq("success") & df["alps"].notna()
osv = df[TIME].notna() & df[EV].isin([0, 1])
eor = df["clinical_EOR"].astype(str).str.upper()
c = df.loc[idh & av & osv & eor.isin(["GTR", "STR"])].copy().reset_index(drop=True)

t = pd.to_numeric(c[TIME]); e = pd.to_numeric(c[EV]).astype(int)
t365 = np.minimum(t, 365); e365 = ((e == 1) & (t < 365)).astype(int)
print(f"N={len(c)}  events={int(e.sum())}  365d events={int(e365.sum())}")
print(f"FULLY NESTED screen over {len(asl_feats)} non-shape ASL features, {N_SEEDS}x{N_SPLITS} folds")

_age = pd.to_numeric(c["clinical_Age at MRI"], errors="coerce")
_age = _age.fillna(_age.median())
covars = pd.DataFrame({
    "age_z": (_age - _age.mean()) / _age.std(ddof=0),
    "sex_male": c["clinical_Sex"].astype(str).str.upper().eq("M").astype(float),
    "mgmt_positive": c["clinical_MGMT status"].astype(str).str.lower().eq("positive").astype(float),
    "mgmt_unknown": (~c["clinical_MGMT status"].astype(str).str.lower()
                     .isin(["positive", "negative"])).astype(float),
    "eor_gtr": c["clinical_EOR"].astype(str).str.upper().eq("GTR").astype(float),
})
logvol = np.log1p(pd.to_numeric(c[VOLCOL], errors="coerce")); logvol = logvol.fillna(logvol.median())
covars_vol = covars.assign(log_tumor_volume=(logvol - logvol.mean()) / logvol.std(ddof=0))

F = {col: pd.to_numeric(c[col], errors="coerce").to_numpy(float) for col in asl_feats}


def nested_oof(dur, evt, counts):
    n = len(c); acc = np.zeros(n); cnt = np.zeros(n)
    tv, ev = np.asarray(dur, float), np.asarray(evt, int)
    for seed in range(N_SEEDS):
        for tr, te in StratifiedKFold(N_SPLITS, shuffle=True, random_state=seed).split(np.zeros(n), ev):
            zs = {}
            for col in asl_feats:
                v = F[col][tr]
                if not np.isfinite(v).any():
                    zs[col] = 0.0; continue
                med = np.nanmedian(v)
                zs[col] = _cox_absz(tv[tr], ev[tr], np.where(np.isfinite(v), v, med))
            sel = sorted(asl_feats, key=lambda k: zs[k], reverse=True)[:TOP_K]
            counts.update(sel)
            cols = []
            for col in sel:
                trv = F[col][tr]; med = np.nanmedian(trv)
                trf = np.where(np.isfinite(trv), trv, med)
                mu, sd = trf.mean(), trf.std(ddof=0); sd = sd if sd > 0 else 1.0
                tev = F[col][te]
                cols.append((np.where(np.isfinite(tev), tev, med) - mu) / sd)
            acc[te] += np.mean(np.vstack(cols), axis=0); cnt[te] += 1
    return acc / np.maximum(cnt, 1)


def z(v):
    v = np.asarray(v, float); sd = v.std(ddof=0); return (v - v.mean()) / (sd if sd > 0 else 1.0)


def fit(dfr, dur, evt):
    cph = CoxPHFitter().fit(dfr.assign(T=np.asarray(dur, float), E=np.asarray(evt, int)), "T", "E")
    s = cph.summary.loc["score"]
    return (float(s["exp(coef)"]), float(s["exp(coef) lower 95%"]),
            float(s["exp(coef) upper 95%"]), float(s["p"]))


rows = []
for label, dur, evt in [("Overall survival", t, e), ("365-day early mortality", t365, e365)]:
    cnts = Counter()
    sc = nested_oof(dur, evt, cnts)
    hr_u = fit(covars.assign(score=z(sc)), dur, evt)
    hr_v = fit(covars_vol.assign(score=z(sc)), dur, evt)
    rho = stats.spearmanr(sc, logvol).statistic
    print(f"\n--- {label} (FULLY NESTED, all {len(asl_feats)} features screened in-fold) ---")
    print(f"   OOF unadjusted      : {hr_u[0]:.2f} ({hr_u[1]:.2f}-{hr_u[2]:.2f}), p={hr_u[3]:.3g}")
    print(f"   OOF VOLUME-ADJUSTED : {hr_v[0]:.2f} ({hr_v[1]:.2f}-{hr_v[2]:.2f}), p={hr_v[3]:.3g}")
    print(f"   Spearman rho(score, volume) = {rho:.3f}")
    top = cnts.most_common(8)
    print("   most-selected features across folds:")
    for f_, k_ in top:
        print(f"      {k_/(N_SEEDS*N_SPLITS):.2f}  {f_}")
    rows.append(dict(analysis=label, version="nested_oof_unadjusted", hr=hr_u[0], lo=hr_u[1], hi=hr_u[2], p=hr_u[3]))
    rows.append(dict(analysis=label, version="nested_oof_volume_adjusted", hr=hr_v[0], lo=hr_v[1],
                     hi=hr_v[2], p=hr_v[3], score_vol_spearman=rho))
    for f_, k_ in cnts.most_common(25):
        rows.append(dict(analysis=label, version="selection_freq", feature=f_, sel_freq=k_ / (N_SEEDS * N_SPLITS)))
pd.DataFrame(rows).to_csv(f"{DST}/oof_corrected_nested_full_screen.csv", index=False)
print("\nSaved oof_corrected_nested_full_screen.csv")
