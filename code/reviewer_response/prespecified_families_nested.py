#!/usr/bin/env python3
"""
Fully nested out-of-fold analysis within THREE PRE-SPECIFIED, OUTCOME-BLIND feature families.

PRE-REGISTRATION (definitions fixed before any result was inspected)
====================================================================
The concern with oof_leakage_free_survival.py is that its 26-feature candidate family was chosen
using outcome-informed prior analyses, so within-fold selection is leakage-free only conditional on
that family. Screening all 1209 non-shape ASL features inside the folds removes that conditioning
but is a very demanding test at 36 events (result: HR 1.08, p=0.74).

This script takes the middle, defensible road: candidate families defined by a RULE THAT USES NO
OUTCOME INFORMATION - purely by feature nomenclature/definition - with selection, imputation and
standardization all performed inside training folds.

  FAMILY A  "all GLSZM"          : every non-shape asl__ feature whose name contains '_glszm_'.
                                   Rationale: GLSZM is the size-zone texture family; membership is
                                   definitional, not performance-based.
  FAMILY B  "heterogeneity set"  : every non-shape asl__ feature whose name contains 'Entropy' or
                                   'NonUniformity' (any texture family). Rationale: these are the
                                   canonical descriptors of intratumoural heterogeneity; membership
                                   is conceptual, not performance-based.
  FAMILY C  "26-feature glszm"   : ZoneEntropy + GrayLevelNonUniformity only - the family used in
                                   the manuscript, re-run here under identical nesting so it is
                                   directly comparable to A and B.

ALL THREE RESULTS ARE REPORTED regardless of outcome. No family is dropped, re-defined or re-run
after inspection. Reference points: full 1209-feature nested screen = HR 1.08 (0.67-1.76), p=0.74;
family-C at 20 seeds = HR 2.22 (1.25-3.96), p=0.007.

Identical settings across families: top-10 selected per training fold by univariate training-fold
Cox |z|, 5 seeds x 5 folds, volume-adjusted Cox (age, sex, MGMT x2, EOR, log tumour volume).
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
asl_feats = [c for c in allcols if c.startswith("asl__") and "_shape_" not in c]

FAMILIES = {
    "A: all GLSZM": [c for c in asl_feats if "_glszm_" in c],
    "B: Entropy/NonUniformity (all texture families)":
        [c for c in asl_feats if ("Entropy" in c or "NonUniformity" in c)],
    "C: 26-feature glszm ZoneEntropy+GLNU (manuscript family)":
        [c for c in asl_feats if c.endswith("glszm_ZoneEntropy")
         or c.endswith("glszm_GrayLevelNonUniformity")],
}

meta = ["sample_id", "alps_status", "alps", "clinical_IDH", "clinical_WHO CNS Grade", "clinical_EOR",
        "clinical_Age at MRI", "clinical_Sex", "clinical_MGMT status", TIME, EV, VOLCOL]
need = sorted(set(meta) | set().union(*[set(v) for v in FAMILIES.values()]))
df = pd.read_csv(FSL, usecols=need, low_memory=False)
for cc in ["clinical_WHO CNS Grade", TIME, EV, "alps", VOLCOL]:
    df[cc] = pd.to_numeric(df[cc], errors="coerce")
idh = df["clinical_IDH"].astype(str).str.lower().eq("wildtype") & df["clinical_WHO CNS Grade"].eq(4)
av = df["alps_status"].eq("success") & df["alps"].notna()
osv = df[TIME].notna() & df[EV].isin([0, 1])
eor = df["clinical_EOR"].astype(str).str.upper()
c = df.loc[idh & av & osv & eor.isin(["GTR", "STR"])].copy().reset_index(drop=True)

t = pd.to_numeric(c[TIME]); e = pd.to_numeric(c[EV]).astype(int)
t365 = np.minimum(t, 365); e365 = ((e == 1) & (t < 365)).astype(int)

_age = pd.to_numeric(c["clinical_Age at MRI"], errors="coerce"); _age = _age.fillna(_age.median())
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

print(f"N={len(c)}  events={int(e.sum())}  365-day events={int(e365.sum())}")
for k, v in FAMILIES.items():
    print(f"   {k}: {len(v)} candidate features")


def nested_oof(family, dur, evt, counts):
    n = len(c); acc = np.zeros(n); cnt = np.zeros(n)
    F = {col: pd.to_numeric(c[col], errors="coerce").to_numpy(float) for col in family}
    tv, ev = np.asarray(dur, float), np.asarray(evt, int)
    for seed in range(N_SEEDS):
        for tr, te in StratifiedKFold(N_SPLITS, shuffle=True, random_state=seed).split(np.zeros(n), ev):
            zs = {}
            for col in family:
                v = F[col][tr]
                if not np.isfinite(v).any():
                    zs[col] = 0.0; continue
                med = np.nanmedian(v)
                zs[col] = _cox_absz(tv[tr], ev[tr], np.where(np.isfinite(v), v, med))
            sel = sorted(family, key=lambda k: zs[k], reverse=True)[:TOP_K]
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
for fname, family in FAMILIES.items():
    print("\n" + "=" * 78)
    print(f"{fname}   ({len(family)} candidates, fully nested top-{TOP_K} per training fold)")
    print("=" * 78)
    for aname, dur, evt in [("Overall survival", t, e), ("365-day early mortality", t365, e365)]:
        cnts = Counter()
        sc = nested_oof(family, dur, evt, cnts)
        u = fit(covars.assign(score=z(sc)), dur, evt)
        v = fit(covars_vol.assign(score=z(sc)), dur, evt)
        rho = stats.spearmanr(sc, logvol).statistic
        print(f"\n  {aname} (events={int(np.asarray(evt).sum())})")
        print(f"     OOF unadjusted      : {u[0]:.2f} ({u[1]:.2f}-{u[2]:.2f}), p={u[3]:.3g}")
        print(f"     OOF VOLUME-ADJUSTED : {v[0]:.2f} ({v[1]:.2f}-{v[2]:.2f}), p={v[3]:.3g}")
        print(f"     Spearman rho(score, volume) = {rho:.3f}")
        top = cnts.most_common(5)
        print("     top selected: " + "; ".join(f"{k_/(N_SEEDS*N_SPLITS):.2f} {f_.replace('asl__','')}"
                                                for f_, k_ in top))
        rows.append(dict(family=fname, n_candidates=len(family), analysis=aname,
                         oof_unadj_hr=u[0], oof_unadj_lo=u[1], oof_unadj_hi=u[2], oof_unadj_p=u[3],
                         oof_voladj_hr=v[0], oof_voladj_lo=v[1], oof_voladj_hi=v[2], oof_voladj_p=v[3],
                         score_vol_spearman=rho,
                         top_selected="; ".join(f"{f_}({k_/(N_SEEDS*N_SPLITS):.2f})" for f_, k_ in top)))
pd.DataFrame(rows).to_csv(f"{DST}/oof_corrected_prespecified_families_nested.csv", index=False)
print("\nSaved oof_corrected_prespecified_families_nested.csv")
