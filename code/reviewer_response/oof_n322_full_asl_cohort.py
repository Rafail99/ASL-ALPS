#!/usr/bin/env python3
"""
PRIMARY ASL ANALYSIS ON THE FULL ASL COHORT (N=322) — leakage-free out-of-fold.

RATIONALE
=========
The published survival cohort (N=110, 79 deaths, 36 at 365 days) is restricted to patients whose
DTI-ALPS QC succeeded. DTI-ALPS is a SECONDARY biomarker in this study and is null in every model;
the primary question — whether ASL radiomic heterogeneity predicts mortality independently of
tumour volume — does not require a valid ALPS measurement. Applying the ALPS restriction to the
ASL analysis therefore discards roughly two thirds of the eligible cohort for no analytic reason.

The correct denominator for the ASL question is every IDH-wildtype WHO grade 4 patient with
GTR/STR resection and known survival status: N=322, 191 deaths.

This matters directly for the reviewer's leakage critique. At N=110 the fully nested screen over
1,209 candidate features had 36 events, so it was hopelessly underpowered and its null result was
uninformative about whether the signal is real. At N=322 that screen becomes a genuinely powered
test.

PRE-COMMITTED SPECIFICATION (fixed before any result was inspected)
==================================================================
Cohort      IDH-wildtype AND WHO grade 4 AND EOR in {GTR, STR} AND valid OS time and event.
            NO DTI-ALPS requirement.
Endpoints   (a) overall survival; (b) 365-day mortality, administratively censored at 365 days.
Score       Leakage-free out-of-fold: within each training fold, select the top-K candidates by
            training-fold univariate Cox |z|, impute with training-fold medians, standardize with
            training-fold means/SDs; held-out score = unweighted mean of those standardized
            features; pooled across folds and averaged across repeats. Endpoint-matched.
Pools       A  pre-specified 26-feature GLSZM ZoneEntropy/GrayLevelNonUniformity family (primary)
            B  all GLSZM features
            C  all Entropy / NonUniformity features, any texture family
            D  all non-shape ASL features (fully nested screen)
Models      OOF unadjusted; OOF volume-adjusted (age, sex, MGMT x2, EOR, log tumour volume).
Repeats     Pool A at 20 repeats x 5 folds (matching the N=110 protocol) and additionally at
            5 repeats for like-for-like comparison with B/C/D, which run at 5 repeats x 5 folds.
Extras      Schoenfeld PH (full follow-up and 365-day window) and three-window time-varying HRs,
            both on pool A's volume-adjusted model.

ALL RESULTS ARE REPORTED AS OBTAINED. No pool is dropped, redefined, or re-run after inspection.
Reference values at N=110: pool A volume-adjusted 365-day HR 2.22 (1.25-3.96) p=0.007;
pool D 1.08 (0.67-1.76) p=0.74.

OUTPUT  oof_n322_primary.csv, oof_n322_schoenfeld.csv, oof_n322_timevarying.csv,
        oof_n322_selection_frequency.csv
"""
from pathlib import Path
import os
import warnings; warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from collections import Counter
from scipy import optimize, stats
from sklearn.model_selection import StratifiedKFold
from lifelines import CoxPHFitter, CoxTimeVaryingFitter
from lifelines.statistics import proportional_hazard_test

PROJ = os.environ.get("UCSF_PROJECT_ROOT", str(Path(__file__).resolve().parents[2]))
FSL = f"{PROJ}/radiomics_outputs/study_tables/fsl_alps_sensitivity/ucsf_full_study_radiomics_clinical_fsl_alps.csv.gz"
DST = f"{PROJ}/radiomics_outputs/study_tables/reviewer_response"
TIME = "clinical_OS"; EV = "clinical_1-dead 0-alive"
VOLCOL = "asl__original_shape_MeshVolume"
TOP_K = 10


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
POOLS = {
    "A: pre-specified 26-feature GLSZM (primary)":
        [c for c in asl_feats if c.endswith("glszm_ZoneEntropy") or c.endswith("glszm_GrayLevelNonUniformity")],
    "B: all GLSZM": [c for c in asl_feats if "_glszm_" in c],
    "C: all Entropy/NonUniformity": [c for c in asl_feats if ("Entropy" in c or "NonUniformity" in c)],
    "D: all non-shape ASL (fully nested)": asl_feats,
}

meta = ["sample_id", "clinical_IDH", "clinical_WHO CNS Grade", "clinical_EOR",
        "clinical_Age at MRI", "clinical_Sex", "clinical_MGMT status", TIME, EV, VOLCOL]
df = pd.read_csv(FSL, usecols=sorted(set(meta) | set(asl_feats)), low_memory=False)
for cc in ["clinical_WHO CNS Grade", TIME, EV, VOLCOL]:
    df[cc] = pd.to_numeric(df[cc], errors="coerce")

idh = df["clinical_IDH"].astype(str).str.lower().eq("wildtype") & df["clinical_WHO CNS Grade"].eq(4)
osv = df[TIME].notna() & df[EV].isin([0, 1])
eor = df["clinical_EOR"].astype(str).str.upper()
c = df.loc[idh & osv & eor.isin(["GTR", "STR"])].copy().reset_index(drop=True)

t = pd.to_numeric(c[TIME]); e = pd.to_numeric(c[EV]).astype(int)
t365 = np.minimum(t, 365); e365 = ((e == 1) & (t < 365)).astype(int)
print(f"COHORT N={len(c)}  deaths={int(e.sum())}  365-day events={int(e365.sum())}")
for k, v in POOLS.items():
    print(f"   {k}: {len(v)} candidates")


def z(v):
    v = np.asarray(v, float); sd = v.std(ddof=0)
    return (v - v.mean()) / (sd if sd > 0 else 1.0)


def zs(s):
    v = pd.to_numeric(s, errors="coerce"); v = v.fillna(v.median()); return z(v)


base = pd.DataFrame({
    "age_z": zs(c["clinical_Age at MRI"]),
    "sex_male": c["clinical_Sex"].astype(str).str.upper().eq("M").astype(float),
    "mgmt_positive": c["clinical_MGMT status"].astype(str).str.lower().eq("positive").astype(float),
    "mgmt_unknown": (~c["clinical_MGMT status"].astype(str).str.lower()
                     .isin(["positive", "negative"])).astype(float),
    "eor_gtr": c["clinical_EOR"].astype(str).str.upper().eq("GTR").astype(float),
})
logvol = np.log1p(pd.to_numeric(c[VOLCOL], errors="coerce")); logvol = logvol.fillna(logvol.median())
covars_vol = base.assign(log_tumor_volume=z(logvol))

F = {col: pd.to_numeric(c[col], errors="coerce").to_numpy(float) for col in asl_feats}


def oof_score(pool, dur, evt, n_seeds, counts=None):
    n = len(c); acc = np.zeros(n); cnt = np.zeros(n)
    tv, ev = np.asarray(dur, float), np.asarray(evt, int)
    for seed in range(n_seeds):
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(np.zeros(n), ev):
            zsc = {}
            for col in pool:
                v = F[col][tr]
                if not np.isfinite(v).any():
                    zsc[col] = 0.0; continue
                med = np.nanmedian(v)
                zsc[col] = _cox_absz(tv[tr], ev[tr], np.where(np.isfinite(v), v, med))
            sel = sorted(pool, key=lambda k: zsc[k], reverse=True)[:TOP_K]
            if counts is not None:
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


def fit(d, dur, evt, term="score"):
    cph = CoxPHFitter().fit(d.assign(T=np.asarray(dur, float), E=np.asarray(evt, int)), "T", "E")
    s = cph.summary.loc[term]
    return (float(s["exp(coef)"]), float(s["exp(coef) lower 95%"]),
            float(s["exp(coef) upper 95%"]), float(s["p"]))


rows = []
scores_A = {}
for pname, pool in POOLS.items():
    seeds_list = [20, 5] if pname.startswith("A") else [5]
    for n_seeds in seeds_list:
        for aname, dur, evt in [("Overall survival", t, e), ("365-day early mortality", t365, e365)]:
            cnts = Counter()
            sc = oof_score(pool, dur, evt, n_seeds, cnts)
            if pname.startswith("A") and n_seeds == 20:
                scores_A[aname] = sc
            u = fit(base.assign(score=z(sc)), dur, evt)
            v = fit(covars_vol.assign(score=z(sc)), dur, evt)
            rho = stats.spearmanr(sc, logvol).statistic
            print(f"\n--- {pname} | {aname} | {n_seeds} repeats (events={int(np.asarray(evt).sum())}) ---")
            print(f"    OOF unadjusted      : {u[0]:.2f} ({u[1]:.2f}-{u[2]:.2f}), p={u[3]:.3g}")
            print(f"    OOF VOLUME-ADJUSTED : {v[0]:.2f} ({v[1]:.2f}-{v[2]:.2f}), p={v[3]:.3g}")
            print(f"    rho(score, volume)  : {rho:.3f}")
            rows.append(dict(pool=pname, n_candidates=len(pool), repeats=n_seeds, analysis=aname,
                             n=len(c), events=int(np.asarray(evt).sum()),
                             oof_unadj_hr=u[0], oof_unadj_lo=u[1], oof_unadj_hi=u[2], oof_unadj_p=u[3],
                             oof_voladj_hr=v[0], oof_voladj_lo=v[1], oof_voladj_hi=v[2], oof_voladj_p=v[3],
                             score_vol_spearman=rho,
                             top5="; ".join(f"{f_}({k_/(n_seeds*5):.2f})" for f_, k_ in cnts.most_common(5))))
            if pname.startswith("A") and n_seeds == 20:
                pd.DataFrame([dict(feature=f_, sel_folds=k_, sel_freq=k_/(n_seeds*5), analysis=aname)
                              for f_, k_ in cnts.most_common()]).to_csv(
                    f"{DST}/oof_n322_selection_frequency_{'OS' if 'Overall' in aname else '365'}.csv",
                    index=False)
pd.DataFrame(rows).to_csv(f"{DST}/oof_n322_primary.csv", index=False)

# ---------------------------------------------------------------- Schoenfeld PH, pool A
print("\n" + "=" * 78 + "\nSchoenfeld PH (pool A, volume-adjusted)\n" + "=" * 78)
ph = []
for label, sc, dur, evt in [("full follow-up", scores_A["Overall survival"], t, e),
                            ("365-day window", scores_A["365-day early mortality"], t365, e365)]:
    d = covars_vol.assign(score=z(sc), T=np.asarray(dur, float), E=np.asarray(evt, int))
    cph = CoxPHFitter(penalizer=0.05).fit(d, "T", "E")
    res = proportional_hazard_test(cph, d, time_transform="rank").summary
    chi = float(res["test_statistic"].sum()); dfree = len(res)
    gp = float(stats.chi2.sf(chi, dfree))
    print(f"\n--- {label} ---")
    for k in res.index:
        print(f"   p[{k:18s}] = {float(res.loc[k,'p']):.3f}")
        ph.append(dict(model=label, covariate=k, schoenfeld_p=float(res.loc[k, "p"])))
    print(f"   GLOBAL chi2={chi:.2f} df={dfree} p={gp:.3f}")
    ph.append(dict(model=label, covariate="GLOBAL", schoenfeld_p=gp, chi2=chi, df=dfree))
pd.DataFrame(ph).to_csv(f"{DST}/oof_n322_schoenfeld.csv", index=False)

# ---------------------------------------------------------------- time-varying, pool A
print("\n" + "=" * 78 + "\nTime-varying HR (pool A, episode-split, volume-adjusted)\n" + "=" * 78)
CUTS = [(0, 180), (180, 365), (365, np.inf)]
s = z(scores_A["Overall survival"])
cv = covars_vol[["age_z", "sex_male", "eor_gtr", "log_tumor_volume"]].to_numpy(float)
tt, ee = t.to_numpy(float), e.to_numpy(int)
recs = []
for i in range(len(tt)):
    for j, (a, b) in enumerate(CUTS):
        if tt[i] <= a:
            continue
        r = dict(id=i, start=a, stop=min(tt[i], b), event=int(ee[i] == 1 and tt[i] <= b),
                 age_z=cv[i, 0], sex_male=cv[i, 1], eor_gtr=cv[i, 2], log_tumor_volume=cv[i, 3])
        for k in range(3):
            r[f"score_w{k}"] = s[i] if k == j else 0.0
        recs.append(r)
dsplit = pd.DataFrame(recs)
ctv = CoxTimeVaryingFitter().fit(dsplit, id_col="id", event_col="event",
                                 start_col="start", stop_col="stop")
tv = []
for k, (lab, (a, b)) in zip(["score_w0", "score_w1", "score_w2"],
                            [("0-180 d", CUTS[0]), ("180-365 d", CUTS[1]), (">365 d", CUTS[2])]):
    r = ctv.summary.loc[k]
    hr, lo_, hi_ = np.exp(r["coef"]), np.exp(r["coef lower 95%"]), np.exp(r["coef upper 95%"])
    nev = int(dsplit[dsplit.start == a].event.sum())
    print(f"   {lab:11s} events={nev:3d}  HR {hr:.2f} ({lo_:.2f}-{hi_:.2f}) p={float(r['p']):.3g}")
    tv.append(dict(method="episode_split", window=lab, events=nev, hr=hr, lo=lo_, hi=hi_, p=float(r["p"])))
pd.DataFrame(tv).to_csv(f"{DST}/oof_n322_timevarying.csv", index=False)
print("\nSaved oof_n322_*.csv")
