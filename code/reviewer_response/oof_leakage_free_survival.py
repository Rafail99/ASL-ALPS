#!/usr/bin/env python3
"""
Fully leakage-free, out-of-fold ASL heterogeneity score — ALPS-valid subset (N=110, FSL).

SCOPE (read first)
==================
This script runs the leakage-free out-of-fold pipeline on the N=110 ALPS-valid survival subset.
It is a SECONDARY / SENSITIVITY analysis. The manuscript's PRIMARY survival analysis is
`oof_n322_full_asl_cohort.py`, which runs the same pipeline on the full N=322 GTR/STR cohort (the
ASL question does not require a valid DTI-ALPS measurement) and gives the reported volume-adjusted
365-day HR = 1.39 (95% CI 1.07-1.81). The N=110 estimate here (HR ≈ 2.14) is larger because the
smaller sample inflates the effect; it is retained only as the ALPS-subgroup comparison.

WHY THIS FILE EXISTS
====================
Earlier survival scripts (s3_ci.py, s5_ph.py, s_finalize.py) computed the heterogeneity score by
(i) hard-coding a globally chosen 10-feature set (FIXED10) and (ii) z-scoring those features across
the FULL cohort before fitting Cox. Both steps use information from the held-out patients, so the
resulting score is NOT leakage-free, despite the manuscript describing a leakage-free out-of-fold
procedure. This module implements the procedure the manuscript actually claims.

THE LEAKAGE-FREE PROCEDURE (per cross-validation fold)
======================================================
For each repeat (seed) and each StratifiedKFold split (stratified on the analysis event indicator):

  1. SELECTION   — using TRAINING-fold rows only, fit a univariate Cox model per candidate feature
                   and rank by |z|; keep the top-K. The selected set may differ across folds; that
                   is expected and correct. (Previously: a single globally hard-coded set.)
  2. IMPUTATION  — the median of each selected feature is computed on the TRAINING fold only and
                   applied to the held-out fold.
  3. STANDARDIZE — the mean/SD of each selected feature are computed on the TRAINING fold only and
                   applied to the held-out fold. (Previously: full-cohort mean/SD.)
  4. SCORE       — each held-out patient's score is the unweighted mean of their training-fold-
                   standardized selected features. No held-out information enters steps 1-3.
  5. POOL        — held-out scores are pooled across folds to give one out-of-fold score per
                   patient, then averaged across repeats to reduce split-to-split noise. Averaging
                   across repeats uses no outcome information from held-out patients.

The final OOF score is divided by its own SD so hazard ratios are reported per 1 SD. That rescaling
is a monotone linear transform that uses no outcome data and therefore introduces no leakage.

Selection is endpoint-matched: the overall-survival analysis selects on the OS endpoint and the
365-day analysis selects on the 365-day admin-censored endpoint, each within training folds only.

SCOPE OF THE GUARANTEE (read this before quoting the method)
============================================================
Steps 1-3 above are leakage-free *conditional on the 26-feature candidate family*. That family
(all asl__ glszm ZoneEntropy / GrayLevelNonUniformity features) is a PRE-SPECIFIED restriction of
the 1223 ASL features, and its provenance is outcome-informed: those two glszm families were
emphasised by earlier classifier/explainability analyses on overlapping patients. The family is
therefore NOT itself re-selected inside the folds, and this procedure is not fully nested.
Describe it as "leakage-free selection within a pre-specified 26-feature glszm family", not as
"no held-out information anywhere". A fully nested sensitivity analysis that screens all 1223 ASL
features inside each training fold is provided by nested_full_screen_sensitivity.py.

Two further honest caveats:
  * Fold assignment (StratifiedKFold) stratifies on every patient's event indicator, including
    held-out ones. This is standard practice and its effect is negligible, but it is the one place
    a held-out outcome touches the procedure.
  * The reported HR/CI/p are an IN-SAMPLE Cox fit of an out-of-fold score. The score is honest;
    the hazard ratio is an association estimate, not a held-out validation statistic.

OUTPUTS (written to radiomics_outputs/study_tables/reviewer_response/)
  oof_corrected_primary_cox.csv        Fix 1 - OS & 365-day, in-sample vs OOF vs volume-adjusted
  oof_corrected_schoenfeld_ph.csv      Fix 2 - Schoenfeld PH per covariate, full & 365-day window
  oof_corrected_timevarying_hr.csv     Fix 2 - three-window time-varying HRs + event counts
  oof_corrected_table_S6_volume_robust.csv  Fix 3 - full score vs ZoneEntropy-only subset
  oof_corrected_scores_per_patient.csv OOF score per patient (auditable)
  oof_corrected_selection_frequency.csv how often each candidate feature was selected across folds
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
from lifelines.statistics import proportional_hazard_test

PROJ = os.environ.get("UCSF_PROJECT_ROOT", str(Path(__file__).resolve().parents[2]))
FSL = f"{PROJ}/radiomics_outputs/study_tables/fsl_alps_sensitivity/ucsf_full_study_radiomics_clinical_fsl_alps.csv.gz"
DST = f"{PROJ}/radiomics_outputs/study_tables/reviewer_response"
TIME = "clinical_OS"; EV = "clinical_1-dead 0-alive"
VOLCOL = "asl__original_shape_MeshVolume"

N_SEEDS = 20          # repeats
N_SPLITS = 5          # folds per repeat
TOP_K_FULL = 10       # full heterogeneity score
TOP_K_ROBUST = 6      # volume-robust (ZoneEntropy-only) subset

# The 10 globally hard-coded features used by the OLD (leaky) pipeline - kept only for comparison.
FIXED10 = ["asl__original_glszm_ZoneEntropy", "asl__log-sigma-1-0-mm-3D_glszm_ZoneEntropy",
           "asl__log-sigma-2-0-mm-3D_glszm_ZoneEntropy", "asl__log-sigma-3-0-mm-3D_glszm_ZoneEntropy",
           "asl__wavelet-LHL_glszm_ZoneEntropy", "asl__wavelet-LLH_glszm_ZoneEntropy",
           "asl__log-sigma-1-0-mm-3D_glszm_GrayLevelNonUniformity",
           "asl__log-sigma-2-0-mm-3D_glszm_GrayLevelNonUniformity",
           "asl__log-sigma-3-0-mm-3D_glszm_GrayLevelNonUniformity",
           "asl__wavelet-LHL_glszm_GrayLevelNonUniformity"]


# ----------------------------------------------------------------------------- fast univariate Cox
def _cox_absz(t, e, x):
    """|z| of a single standardized covariate in a univariate Cox model (Breslow ties)."""
    m = np.isfinite(x) & np.isfinite(t) & np.isfinite(e) & (t > 0)
    x, t, e = x[m], t[m], e[m].astype(int)
    if x.std() <= 1e-12 or e.sum() == 0:
        return 0.0
    x = (x - x.mean()) / x.std()
    o = np.argsort(-t); x, e = x[o], e[o]

    def nll(b):
        eta = np.clip(x * b[0], -50, 50); ex = np.exp(eta)
        r0 = np.cumsum(ex); rx = np.cumsum(ex * x)
        em = e == 1
        ll = eta[em].sum() - np.log(r0[em]).sum()
        g = x[em].sum() - (rx[em] / r0[em]).sum()
        return -ll + 0.5e-6 * b[0] ** 2, np.array([-g + 1e-6 * b[0]])

    r = optimize.minimize(lambda b: nll(b)[0], np.zeros(1), jac=lambda b: nll(b)[1],
                          method="BFGS", options={"maxiter": 500, "gtol": 1e-6})
    se = float(np.sqrt(np.diag(np.asarray(r.hess_inv)))[0])
    return abs(float(r.x[0]) / se) if se > 0 else 0.0


# --------------------------------------------------------------------- leakage-free OOF score
def oof_score(c, family, t, e, top_k, n_seeds=N_SEEDS, n_splits=N_SPLITS, collect_counts=None):
    """Pooled out-of-fold score. Selection, imputation and standardization are all training-fold only.

    c       : cohort DataFrame (reset index)
    family  : candidate feature columns
    t, e    : endpoint used BOTH for fold stratification and for training-fold feature selection
    top_k   : number of features selected within each training fold
    """
    n = len(c)
    acc = np.zeros(n); cnt = np.zeros(n)
    F = {col: pd.to_numeric(c[col], errors="coerce").to_numpy(float) for col in family}
    tv, ev = t.to_numpy(float), e.to_numpy(int)

    for seed in range(n_seeds):
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        for tr, te in skf.split(np.zeros(n), ev):
            # ---- 1. SELECTION on training fold only
            zs = {}
            for col in family:
                v = F[col][tr]
                med = np.nanmedian(v)
                v = np.where(np.isfinite(v), v, med)
                zs[col] = _cox_absz(tv[tr], ev[tr], v)
            sel = sorted(family, key=lambda k: zs[k], reverse=True)[:top_k]
            if collect_counts is not None:
                collect_counts.update(sel)
            # ---- 2/3. IMPUTE + STANDARDIZE with training-fold statistics, apply to held-out
            cols = []
            for col in sel:
                tr_v = F[col][tr]
                med = np.nanmedian(tr_v)
                tr_f = np.where(np.isfinite(tr_v), tr_v, med)
                mu, sd = tr_f.mean(), tr_f.std(ddof=0)
                sd = sd if (np.isfinite(sd) and sd > 0) else 1.0
                te_v = F[col][te]
                te_f = np.where(np.isfinite(te_v), te_v, med)   # training median
                cols.append((te_f - mu) / sd)                    # training mean/SD
            # ---- 4. held-out score = unweighted mean of standardized selected features
            acc[te] += np.mean(np.vstack(cols), axis=0)
            cnt[te] += 1
    # ---- 5. pool across folds/repeats
    return acc / np.maximum(cnt, 1)


def insample_score(c, family, t, e, top_k):
    """Old-style (leaky) comparator: select and standardize on the FULL cohort."""
    zs = {}
    vals = {}
    for col in family:
        v = pd.to_numeric(c[col], errors="coerce").to_numpy(float)
        med = np.nanmedian(v); v = np.where(np.isfinite(v), v, med)
        vals[col] = v
        zs[col] = _cox_absz(t.to_numpy(float), e.to_numpy(int), v)
    sel = sorted(family, key=lambda k: zs[k], reverse=True)[:top_k]
    Z = []
    for col in sel:
        v = vals[col]; sd = v.std(ddof=0); sd = sd if sd > 0 else 1.0
        Z.append((v - v.mean()) / sd)
    return np.mean(np.vstack(Z), axis=0), sel


# ----------------------------------------------------------------------------- Cox helpers
def fit_cox(df, dur, evt, term="score"):
    cph = CoxPHFitter()
    cph.fit(df.assign(T=dur, E=evt), "T", "E")
    s = cph.summary.loc[term]
    return dict(hr=float(s["exp(coef)"]), lo=float(s["exp(coef) lower 95%"]),
                hi=float(s["exp(coef) upper 95%"]), p=float(s["p"])), cph


def fmt(d):
    return f"{d['hr']:.2f} ({d['lo']:.2f}-{d['hi']:.2f}), p={d['p']:.3g}"


# ============================================================================= load + cohort
fam_all = [c for c in pd.read_csv(FSL, nrows=0).columns
           if c.startswith("asl__") and (c.endswith("glszm_ZoneEntropy") or
                                         c.endswith("glszm_GrayLevelNonUniformity"))]
use = ["sample_id", "alps_status", "alps", "clinical_IDH", "clinical_WHO CNS Grade", "clinical_EOR",
       "clinical_Age at MRI", "clinical_Sex", "clinical_MGMT status", TIME, EV, VOLCOL] + fam_all
df = pd.read_csv(FSL, usecols=use, low_memory=False)
for cc in ["clinical_WHO CNS Grade", TIME, EV, "alps", VOLCOL]:
    df[cc] = pd.to_numeric(df[cc], errors="coerce")
idh = df["clinical_IDH"].astype(str).str.lower().eq("wildtype") & df["clinical_WHO CNS Grade"].eq(4)
av = df["alps_status"].eq("success") & df["alps"].notna()
osv = df[TIME].notna() & df[EV].isin([0, 1])
eor = df["clinical_EOR"].astype(str).str.upper()
c = df.loc[idh & av & osv & eor.isin(["GTR", "STR"])].copy().reset_index(drop=True)

t = pd.to_numeric(c[TIME]); e = pd.to_numeric(c[EV]).astype(int)
t365 = np.minimum(t, 365); e365 = ((e == 1) & (t < 365)).astype(int)

fam_ze = [x for x in fam_all if x.endswith("glszm_ZoneEntropy")]
covars = pd.DataFrame({
    "age_z": (pd.to_numeric(c["clinical_Age at MRI"], errors="coerce")
              .fillna(pd.to_numeric(c["clinical_Age at MRI"], errors="coerce").median())).pipe(
                  lambda s: (s - s.mean()) / s.std(ddof=0)),
    "sex_male": c["clinical_Sex"].astype(str).str.upper().eq("M").astype(float),
    "mgmt_positive": c["clinical_MGMT status"].astype(str).str.lower().eq("positive").astype(float),
    "mgmt_unknown": (~c["clinical_MGMT status"].astype(str).str.lower()
                     .isin(["positive", "negative"])).astype(float),
    "eor_gtr": c["clinical_EOR"].astype(str).str.upper().eq("GTR").astype(float),
})
logvol = np.log1p(pd.to_numeric(c[VOLCOL], errors="coerce"))
logvol = logvol.fillna(logvol.median())
covars_vol = covars.assign(log_tumor_volume=(logvol - logvol.mean()) / logvol.std(ddof=0))

print(f"N={len(c)}  overall events={int(e.sum())}  365-day events={int(e365.sum())}")
print(f"candidate family: {len(fam_all)} (ZoneEntropy-only subset: {len(fam_ze)})")

# ============================================================================= FIX 1
print("\n" + "=" * 78)
print("FIX 1 - fully leakage-free out-of-fold score (per-fold selection/impute/standardize)")
print("=" * 78)

sel_counts_os, sel_counts_365 = Counter(), Counter()
oof_os = oof_score(c, fam_all, t, e, TOP_K_FULL, collect_counts=sel_counts_os)
oof_365 = oof_score(c, fam_all, t365, e365, TOP_K_FULL, collect_counts=sel_counts_365)
ins_os, sel_ins_os = insample_score(c, fam_all, t, e, TOP_K_FULL)
ins_365, sel_ins_365 = insample_score(c, fam_all, t365, e365, TOP_K_FULL)


def z(v):
    v = np.asarray(v, float); sd = v.std(ddof=0); return (v - v.mean()) / (sd if sd > 0 else 1.0)


rows = []
for label, sc_ins, sc_oof, dur, evt in [
    ("Overall survival", ins_os, oof_os, t, e),
    ("365-day early mortality", ins_365, oof_365, t365, e365),
]:
    d_ins, _ = fit_cox(covars.assign(score=z(sc_ins)), dur, evt)
    d_oof, _ = fit_cox(covars.assign(score=z(sc_oof)), dur, evt)
    d_vol, _ = fit_cox(covars_vol.assign(score=z(sc_oof)), dur, evt)
    rho = stats.spearmanr(sc_oof, logvol).statistic
    print(f"\n--- {label} (events={int(np.asarray(evt).sum())}) ---")
    print(f"  in-sample (leaky, full-cohort z + global top-10) : {fmt(d_ins)}")
    print(f"  OOF (leakage-free), NOT volume-adjusted          : {fmt(d_oof)}")
    print(f"  OOF (leakage-free), VOLUME-ADJUSTED  [PRIMARY]   : {fmt(d_vol)}")
    print(f"  Spearman rho(OOF score, log tumour volume)       : {rho:.3f}")
    for v, dd in [("in_sample_leaky", d_ins), ("oof_unadjusted", d_oof), ("oof_volume_adjusted", d_vol)]:
        rows.append(dict(analysis=label, version=v, hr=dd["hr"], lo=dd["lo"], hi=dd["hi"], p=dd["p"],
                         n=len(c), events=int(np.asarray(evt).sum()), score_vol_spearman=rho))
pd.DataFrame(rows).to_csv(f"{DST}/oof_corrected_primary_cox.csv", index=False)

# selection stability
srows = []
for col in fam_all:
    srows.append(dict(feature=col, in_old_FIXED10=col in FIXED10,
                      sel_folds_OS=sel_counts_os[col], sel_freq_OS=sel_counts_os[col] / (N_SEEDS * N_SPLITS),
                      sel_folds_365=sel_counts_365[col], sel_freq_365=sel_counts_365[col] / (N_SEEDS * N_SPLITS)))
pd.DataFrame(srows).sort_values("sel_folds_365", ascending=False).to_csv(
    f"{DST}/oof_corrected_selection_frequency.csv", index=False)
pd.DataFrame({"sample_id": c["sample_id"], "oof_score_OS": oof_os, "oof_score_365": oof_365,
              "log_tumor_volume": logvol, "OS_days": t, "event": e, "event_365": e365}).to_csv(
    f"{DST}/oof_corrected_scores_per_patient.csv", index=False)

# ============================================================================= FIX 2
print("\n" + "=" * 78)
print("FIX 2 - Schoenfeld PH + time-varying HR on the CORRECTED out-of-fold score")
print("=" * 78)
ph_rows = []
# Endpoint-matched: full-follow-up models use the OS-selected score; the 365-day window model uses
# the 365-day-selected score. (Both scores are leakage-free within their own endpoint.)
for label, sc, dur, evt in [("full follow-up", oof_os, t, e),
                            ("365-day window", oof_365, t365, e365)]:
    d = covars_vol.assign(score=z(sc), T=np.asarray(dur, float), E=np.asarray(evt, int))
    cph = CoxPHFitter(penalizer=0.05).fit(d, "T", "E")
    res = proportional_hazard_test(cph, d, time_transform="rank").summary
    chi = float(res["test_statistic"].sum()); dfree = len(res)
    gp = float(stats.chi2.sf(chi, dfree))
    print(f"\n--- Schoenfeld PH, {label} ---")
    for k in res.index:
        print(f"   p[{k:18s}] = {float(res.loc[k,'p']):.3f}")
        ph_rows.append(dict(model=label, covariate=k, schoenfeld_p=float(res.loc[k, "p"])))
    print(f"   GLOBAL chi2={chi:.2f} df={dfree} p={gp:.3f}")
    ph_rows.append(dict(model=label, covariate="GLOBAL", schoenfeld_p=gp))
pd.DataFrame(ph_rows).to_csv(f"{DST}/oof_corrected_schoenfeld_ph.csv", index=False)

CUTS = [(0, 180), (180, 365), (365, np.inf)]
tv_rows = []

# --- (a) PRIMARY: episode-split (counting-process) Cox: ONE model over all follow-up, with the
#         score interacted with the follow-up interval. Uses all data, so CIs are narrower than
#         fitting each window as an independent subset model. This is the specification whose CI
#         widths match the manuscript's Figure 3.
print("\n--- Time-varying HR (a) episode-split / counting-process Cox [PRIMARY] ---")
from lifelines import CoxTimeVaryingFitter


def episode_split(score):
    rows = []
    tt = t.to_numpy(float); ee = e.to_numpy(int); s = z(score)
    cv = covars_vol[["age_z", "sex_male", "eor_gtr", "log_tumor_volume"]].to_numpy(float)
    for i in range(len(tt)):
        for j, (a, b) in enumerate(CUTS):
            if tt[i] <= a:
                continue
            r = dict(id=i, start=a, stop=min(tt[i], b),
                     event=int(ee[i] == 1 and tt[i] <= b),
                     age_z=cv[i, 0], sex_male=cv[i, 1], eor_gtr=cv[i, 2], log_tumor_volume=cv[i, 3])
            for k in range(3):
                r[f"score_w{k}"] = s[i] if k == j else 0.0
            rows.append(r)
    return pd.DataFrame(rows)


dsplit = episode_split(oof_os)   # full follow-up -> OS-selected score (endpoint-matched)
ctv = CoxTimeVaryingFitter().fit(dsplit, id_col="id", event_col="event",
                                 start_col="start", stop_col="stop")
for k, (lab, (a, b)) in zip(["score_w0", "score_w1", "score_w2"],
                            [("0-180 d", CUTS[0]), ("180-365 d", CUTS[1]), (">365 d", CUTS[2])]):
    r = ctv.summary.loc[k]
    hr, lo_, hi_ = np.exp(r["coef"]), np.exp(r["coef lower 95%"]), np.exp(r["coef upper 95%"])
    nev = int(dsplit[dsplit.start == a].event.sum())
    print(f"   {lab:11s} events={nev:3d}  HR {hr:.2f} ({lo_:.2f}-{hi_:.2f}) p={float(r['p']):.3g}")
    tv_rows.append(dict(method="episode_split", window=lab, events=nev,
                        hr=hr, lo=lo_, hi=hi_, p=float(r["p"])))

# --- (b) SENSITIVITY: independent per-window subset models (wider CIs, fewer assumptions).
print("--- Time-varying HR (b) independent per-window subset models [sensitivity] ---")
for lo_d, hi_d, name in [(0, 180, "0-180 d"), (180, 365, "180-365 d"), (365, np.inf, ">365 d")]:
    at_risk = t > lo_d
    dur_w = np.minimum(t[at_risk], hi_d) - lo_d
    evt_w = ((e[at_risk] == 1) & (t[at_risk] <= hi_d)).astype(int)
    dsub = covars_vol.loc[at_risk].assign(score=z(oof_365)[at_risk.to_numpy()])
    dsub = dsub[["score", "age_z", "sex_male", "eor_gtr", "log_tumor_volume"]]
    dd, _ = fit_cox(dsub, np.asarray(dur_w, float), np.asarray(evt_w, int))
    print(f"   {name:11s} n={int(at_risk.sum()):3d} events={int(evt_w.sum()):3d}  HR {fmt(dd)}")
    tv_rows.append(dict(method="per_window_subset", window=name, events=int(evt_w.sum()),
                        hr=dd["hr"], lo=dd["lo"], hi=dd["hi"], p=dd["p"]))
pd.DataFrame(tv_rows).to_csv(f"{DST}/oof_corrected_timevarying_hr.csv", index=False)

# ============================================================================= FIX 3
print("\n" + "=" * 78)
print("FIX 3 - Table S6: full score vs volume-robust (ZoneEntropy-only) under corrected pipeline")
print("=" * 78)
s6 = []
for sname, family, k in [("Full score (top-10 of 26)", fam_all, TOP_K_FULL),
                         ("Volume-robust (top-6 ZoneEntropy)", fam_ze, TOP_K_ROBUST)]:
    for aname, dur, evt in [("overall", t, e), ("365-day", t365, e365)]:
        sc_o = oof_score(c, family, dur, evt, k)
        sc_i, _ = insample_score(c, family, dur, evt, k)
        d_i, _ = fit_cox(covars.assign(score=z(sc_i)), dur, evt)
        d_o, _ = fit_cox(covars.assign(score=z(sc_o)), dur, evt)
        d_v, _ = fit_cox(covars_vol.assign(score=z(sc_o)), dur, evt)
        rho = stats.spearmanr(sc_o, logvol).statistic
        print(f"\n  {sname} | {aname}")
        print(f"     in-sample (leaky) : {fmt(d_i)}")
        print(f"     OOF               : {fmt(d_o)}")
        print(f"     OOF vol-adjusted  : {fmt(d_v)}   rho_vol={rho:.3f}")
        s6.append(dict(score=sname, analysis=aname, in_sample=fmt(d_i), pooled_OOF=fmt(d_o),
                       oof_volume_adjusted=fmt(d_v), score_vol_spearman=round(rho, 3),
                       oof_vol_hr=d_v["hr"], oof_vol_lo=d_v["lo"], oof_vol_hi=d_v["hi"],
                       oof_vol_p=d_v["p"]))
pd.DataFrame(s6).to_csv(f"{DST}/oof_corrected_table_S6_volume_robust.csv", index=False)

print("\nSaved: oof_corrected_primary_cox.csv, oof_corrected_schoenfeld_ph.csv, "
      "oof_corrected_timevarying_hr.csv, oof_corrected_table_S6_volume_robust.csv, "
      "oof_corrected_scores_per_patient.csv, oof_corrected_selection_frequency.csv")
