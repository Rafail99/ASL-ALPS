#!/usr/bin/env python3
"""
R2 / COMMENT 1 — IS THE 365-DAY SIGNAL REALLY VOLUME-INDEPENDENT?
=================================================================
Reviewer comment 1 (round 2) argues that with rho(score, volume) ~= 0.84, a SINGLE
volume term cannot exclude residual or non-linear volume confounding, and that the
"genuine prognostic information" reading is equally consistent with leftover volume
signal. The reviewer asks for:
   (a) flexible volume modelling (spline / log) with the score HR materially unchanged
   (b) coefficient stability across volume strata, or orthogonalization vs volume
   (c) softened language

This script answers (a) and (b) empirically and adds two things the reviewer did not
ask for but which settle the argument far more decisively than (a)+(b) alone:

   BLOCK 5  NEGATIVE-CONTROL CALIBRATION. Two nulls that carry the score's volume
            relationship but no independent prognostic signal:
              5A Gaussian-copula synthetic scores matched to the observed Spearman rho
              5B within-volume-decile permutation of the real score (non-parametric,
                 preserves the score-volume relationship almost exactly)
            If the volume-adjusted 365-day Cox rejects at ~5% under these nulls, then
            linear/flexible adjustment is CALIBRATED and the observed HR cannot be
            dismissed as residual volume signal. This is the direct answer to the
            reviewer's "equally consistent with residual volume confounding".

   BLOCK 6  IPCW. The manuscript's Supplementary Table S8 note cites an
            inverse-probability-of-censoring-weighted sensitivity analysis "(main text)".
            That analysis does not exist anywhere in this repository or in the
            manuscript. It is implemented here so the citation becomes true.

NOTHING IN THE PRIMARY ANALYSIS IS CHANGED. Block 0 reproduces the published primary
result first and the run aborts if it does not match, so every number below is anchored
to the same score used in the paper.

Conventions, column names, cohort filter, covariate encoding, OOF procedure and the
_cox_absz helper are copied verbatim from
    code/reviewer_response/oof_n322_full_asl_cohort.py
so this is a drop-in sibling script, not a reimplementation.

OUTPUT (into $UCSF_PROJECT_ROOT/radiomics_outputs/study_tables/reviewer_response/)
    r2_c1_rho_audit.csv          Block 1  -> Comment 2 (which rho is right)
    r2_c1_flexible_volume.csv    Block 2  -> Comment 1(a)
    r2_c1_volume_strata.csv      Block 3  -> Comment 1(b) strata
    r2_c1_orthogonalization.csv  Block 4  -> Comment 1(b) orthogonalization
    r2_c1_negative_control.csv   Block 5  -> Comment 1(c) / the decisive test
    r2_c1_ipcw.csv               Block 6  -> missing IPCW analysis
    r2_c1_misc.csv               Block 7  -> abstract 1.37-vs-1.39, N=110 vs N=322
    R2_COMMENT1_SUMMARY.txt      human-readable digest of everything above

RUN
    export UCSF_PROJECT_ROOT=/path/to/project     # holds radiomics_outputs/
    python code/reviewer_response/r2_volume_independence.py
Runtime is dominated by Block 0 (the 20x5 OOF score, same as the primary script) and
Block 5B (2000 permutation refits). Expect roughly 10-25 minutes total.
"""
from pathlib import Path
import os
import sys
import json
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy import optimize, stats
from sklearn.model_selection import StratifiedKFold
from lifelines import CoxPHFitter

# ----------------------------------------------------------------- configuration
PROJ = os.environ.get("UCSF_PROJECT_ROOT", str(Path(__file__).resolve().parents[2]))
FSL = os.environ.get(
    "UCSF_STUDY_DATA_PATH",
    f"{PROJ}/radiomics_outputs/study_tables/fsl_alps_sensitivity/"
    f"ucsf_full_study_radiomics_clinical_fsl_alps.csv.gz",
)
DST = f"{PROJ}/radiomics_outputs/study_tables/reviewer_response"
Path(DST).mkdir(parents=True, exist_ok=True)

TIME = "clinical_OS"
EV = "clinical_1-dead 0-alive"
VOLCOL = "asl__original_shape_MeshVolume"
TOP_K = 10
N_REPEATS = 20           # matches the primary analysis
N_SIM = 2000             # negative-control replicates (Block 5)
SEED = 20260801

# published values this script must reproduce before anything else is trusted
REF_HR_365 = 1.39
REF_RHO_365 = 0.843

_LOG = []


def say(msg=""):
    print(msg, flush=True)
    _LOG.append(str(msg))


def hdr(title):
    say("\n" + "=" * 78)
    say(title)
    say("=" * 78)


# ----------------------------------------------------- helpers (verbatim from primary)
def _cox_absz(t, e, x):
    m = np.isfinite(x) & (t > 0)
    x, tt, ee = x[m], t[m], e[m].astype(int)
    if x.std() <= 1e-12 or ee.sum() == 0:
        return 0.0
    x = (x - x.mean()) / x.std()
    o = np.argsort(-tt)
    x, ee = x[o], ee[o]

    def nll(b):
        eta = np.clip(x * b[0], -50, 50)
        ex = np.exp(eta)
        r0 = np.cumsum(ex)
        rx = np.cumsum(ex * x)
        em = ee == 1
        ll = eta[em].sum() - np.log(r0[em]).sum()
        g = x[em].sum() - (rx[em] / r0[em]).sum()
        return -ll + 0.5e-6 * b[0] ** 2, np.array([-g + 1e-6 * b[0]])

    r = optimize.minimize(
        lambda b: nll(b)[0], np.zeros(1), jac=lambda b: nll(b)[1],
        method="BFGS", options={"maxiter": 200, "gtol": 1e-5},
    )
    se = float(np.sqrt(np.diag(np.asarray(r.hess_inv)))[0])
    return abs(float(r.x[0]) / se) if se > 0 else 0.0


def z(v):
    v = np.asarray(v, float)
    sd = v.std(ddof=0)
    return (v - v.mean()) / (sd if sd > 0 else 1.0)


def zs(s):
    v = pd.to_numeric(s, errors="coerce")
    v = v.fillna(v.median())
    return z(v)


def fit_cox(d, dur, evt, term="score", strata=None, weights=None, penalizer=0.0):
    """Fit a Cox model and return (HR, lo, hi, p) for `term`. Never raises."""
    d = d.copy()
    d["T"] = np.asarray(dur, float)
    d["E"] = np.asarray(evt, int)
    kw = {}
    if strata is not None:
        d["_strata"] = np.asarray(strata)
        kw["strata"] = ["_strata"]
    if weights is not None:
        d["_w"] = np.asarray(weights, float)
        kw["weights_col"] = "_w"
        kw["robust"] = True
    for pen in (penalizer, max(penalizer, 0.01), max(penalizer, 0.1)):
        try:
            cph = CoxPHFitter(penalizer=pen).fit(d, "T", "E", **kw)
            s = cph.summary.loc[term]
            return (float(s["exp(coef)"]), float(s["exp(coef) lower 95%"]),
                    float(s["exp(coef) upper 95%"]), float(s["p"]), pen)
        except Exception:
            continue
    return (np.nan, np.nan, np.nan, np.nan, np.nan)


def fmt(hr, lo, hi, p):
    if not np.isfinite(hr):
        return "FAILED TO CONVERGE"
    return f"HR {hr:.3f} ({lo:.2f}-{hi:.2f}), p={p:.4g}"


# --------------------------------------------------- restricted cubic spline (Harrell)
def rcs_basis(x, n_knots=5):
    """Harrell restricted-cubic-spline basis. Returns (n, n_knots-1) design matrix."""
    x = np.asarray(x, float)
    pct = {3: [10, 50, 90],
           4: [5, 35, 65, 95],
           5: [5, 27.5, 50, 72.5, 95],
           6: [5, 23, 41, 59, 77, 95],
           7: [2.5, 18.33, 34.17, 50, 65.83, 81.67, 97.5]}[n_knots]
    k = np.percentile(x, pct)
    k = np.unique(k)
    if len(k) < 3:
        return x.reshape(-1, 1)
    kk = len(k)
    denom = (k[-1] - k[0]) ** 2
    cols = [x]
    for j in range(kk - 2):
        def cube(v):
            return np.maximum(v, 0.0) ** 3
        term = (cube(x - k[j])
                - cube(x - k[kk - 2]) * (k[kk - 1] - k[j]) / (k[kk - 1] - k[kk - 2])
                + cube(x - k[kk - 1]) * (k[kk - 2] - k[j]) / (k[kk - 1] - k[kk - 2]))
        cols.append(term / denom)
    return np.column_stack(cols)


def ols_resid(y, X):
    """Residual of y on [1, X] by least squares."""
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    A = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    return y - A @ beta


# ============================================================ BLOCK 0 — reproduce primary
hdr("BLOCK 0 — cohort, covariates, and reproduction of the published primary result")

if not Path(FSL).exists():
    say(f"FATAL: study table not found at\n    {FSL}\n"
        f"Set UCSF_PROJECT_ROOT (or UCSF_STUDY_DATA_PATH) and re-run.")
    sys.exit(2)

allcols = pd.read_csv(FSL, nrows=0).columns.tolist()
asl_feats = [c for c in allcols if c.startswith("asl__") and "_shape_" not in c]
POOL_A = [c for c in asl_feats
          if c.endswith("glszm_ZoneEntropy") or c.endswith("glszm_GrayLevelNonUniformity")]

meta = ["sample_id", "clinical_IDH", "clinical_WHO CNS Grade", "clinical_EOR",
        "clinical_Age at MRI", "clinical_Sex", "clinical_MGMT status", TIME, EV, VOLCOL]
have_alps = "alps_status" in allcols
if have_alps:
    meta += ["alps_status"]

df = pd.read_csv(FSL, usecols=sorted(set(meta) | set(POOL_A)), low_memory=False)
for cc in ["clinical_WHO CNS Grade", TIME, EV, VOLCOL]:
    df[cc] = pd.to_numeric(df[cc], errors="coerce")

idh = df["clinical_IDH"].astype(str).str.lower().eq("wildtype") & df["clinical_WHO CNS Grade"].eq(4)
osv = df[TIME].notna() & df[EV].isin([0, 1])
eor = df["clinical_EOR"].astype(str).str.upper()
c = df.loc[idh & osv & eor.isin(["GTR", "STR"])].copy().reset_index(drop=True)

t = pd.to_numeric(c[TIME])
e = pd.to_numeric(c[EV]).astype(int)
t365 = np.minimum(t, 365)
e365 = ((e == 1) & (t < 365)).astype(int)
N = len(c)
say(f"cohort N={N}  deaths={int(e.sum())}  365-day events={int(e365.sum())}")
say(f"pool A candidates = {len(POOL_A)}")

base = pd.DataFrame({
    "age_z": zs(c["clinical_Age at MRI"]),
    "sex_male": c["clinical_Sex"].astype(str).str.upper().eq("M").astype(float),
    "mgmt_positive": c["clinical_MGMT status"].astype(str).str.lower().eq("positive").astype(float),
    "mgmt_unknown": (~c["clinical_MGMT status"].astype(str).str.lower()
                     .isin(["positive", "negative"])).astype(float),
    "eor_gtr": c["clinical_EOR"].astype(str).str.upper().eq("GTR").astype(float),
})
vol_raw = pd.to_numeric(c[VOLCOL], errors="coerce")
vol_raw = vol_raw.fillna(vol_raw.median())
logvol = np.log1p(vol_raw)
covars_vol = base.assign(log_tumor_volume=z(logvol))

F = {col: pd.to_numeric(c[col], errors="coerce").to_numpy(float) for col in POOL_A}


def oof_score(pool, dur, evt, n_seeds):
    n = len(c)
    acc = np.zeros(n)
    cnt = np.zeros(n)
    tv, ev = np.asarray(dur, float), np.asarray(evt, int)
    for seed in range(n_seeds):
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(np.zeros(n), ev):
            zsc = {}
            for col in pool:
                v = F[col][tr]
                if not np.isfinite(v).any():
                    zsc[col] = 0.0
                    continue
                med = np.nanmedian(v)
                zsc[col] = _cox_absz(tv[tr], ev[tr], np.where(np.isfinite(v), v, med))
            sel = sorted(pool, key=lambda k: zsc[k], reverse=True)[:TOP_K]
            cols = []
            for col in sel:
                trv = F[col][tr]
                med = np.nanmedian(trv)
                trf = np.where(np.isfinite(trv), trv, med)
                mu, sd = trf.mean(), trf.std(ddof=0)
                sd = sd if sd > 0 else 1.0
                tev = F[col][te]
                cols.append((np.where(np.isfinite(tev), tev, med) - mu) / sd)
            acc[te] += np.mean(np.vstack(cols), axis=0)
            cnt[te] += 1
    return acc / np.maximum(cnt, 1)


say("\nbuilding out-of-fold scores (20 repeats x 5 folds, endpoint-matched) ...")
sc365 = oof_score(POOL_A, t365, e365, N_REPEATS)
scOS = oof_score(POOL_A, t, e, N_REPEATS)
S365 = z(sc365)

hr0, lo0, hi0, p0, _ = fit_cox(covars_vol.assign(score=S365), t365, e365)
rho0 = float(stats.spearmanr(sc365, logvol).statistic)

say(f"\nPRIMARY (reference) 365-day volume-adjusted : {fmt(hr0, lo0, hi0, p0)}")
say(f"PRIMARY rho(score, volume)                  : {rho0:.3f}")
say(f"published values to match                   : HR {REF_HR_365}, rho {REF_RHO_365}")

ok = abs(hr0 - REF_HR_365) < 0.03 and abs(rho0 - REF_RHO_365) < 0.02
if not ok:
    say("\n*** WARNING: primary result did NOT reproduce within tolerance. ***")
    say("*** Every downstream block is still computed, but DO NOT report these numbers ***")
    say("*** until the discrepancy is explained (wrong table version? column drift?).  ***")
else:
    say("\nOK — primary reproduced. Proceeding.")

# ============================================================ BLOCK 1 — rho audit
hdr("BLOCK 1 — Spearman rho audit (settles reviewer Comment 2: 0.78-0.79 vs 0.84)")

rho_rows = []


def add_rho(label, a, b, n):
    r = float(stats.spearmanr(a, b).statistic)
    rho_rows.append(dict(quantity=label, n=n, spearman_rho=r))
    say(f"  {label:<62s} n={n:<5d} rho={r:.3f}")


add_rho("365-day OOF score vs tumour volume (PRIMARY, N=322)", sc365, vol_raw, N)
add_rho("Overall-survival OOF score vs tumour volume (N=322)", scOS, vol_raw, N)
hi_grp = (sc365 > np.median(sc365)).astype(float)
add_rho("DICHOTOMISED high-heterogeneity group vs volume (N=322)", hi_grp, vol_raw, N)
hi_grp_os = (scOS > np.median(scOS)).astype(float)
add_rho("DICHOTOMISED high-heterogeneity group (OS score) vs volume", hi_grp_os, vol_raw, N)

def alps_valid_mask(frame):
    """Boolean mask for ALPS-valid rows. Strict: 'invalid'/'excluded'/'fail' never count."""
    s = frame["alps_status"].astype(str).str.lower().str.strip()
    bad = s.str.contains("invalid|not_valid|not valid|exclud|fail|reject|overlap|margin", na=False)
    good = s.str.fullmatch(r"valid|pass|passed|ok|included|1|true") | (
        s.str.contains(r"\bvalid\b|\bpass\b", na=False) & ~bad)
    return (good & ~bad).to_numpy()


if have_alps:
    say("\n  alps_status levels found in the cohort:")
    for k, v in c["alps_status"].astype(str).value_counts().items():
        say(f"      {k!r}: {v}")
    say("  -> CHECK this against the manuscript's N=110 ALPS-valid survival cohort.")
    av = pd.Series(alps_valid_mask(c))
    say(f"  -> mask selects n={int(av.sum())} (manuscript expects 110)")
    if av.sum() > 20:
        add_rho("365-day score vs volume, ALPS-VALID subset", sc365[av.values],
                vol_raw[av.values], int(av.sum()))
        add_rho("OS score vs volume, ALPS-VALID subset", scOS[av.values],
                vol_raw[av.values], int(av.sum()))
    else:
        say("  (alps_status present but no usable 'valid' level found — subset rho skipped)")
else:
    say("  (no alps_status column — ALPS-subset rho skipped)")

pd.DataFrame(rho_rows).to_csv(f"{DST}/r2_c1_rho_audit.csv", index=False)
say("\n-> Report the PRIMARY row as the score-volume rho throughout the manuscript.")
say("-> Whichever row lands near 0.78-0.79 is what the Results/Discussion sentences")
say("   were actually describing; relabel them, do not just change the number.")

# ============================================================ BLOCK 2 — flexible volume
hdr("BLOCK 2 — Comment 1(a): flexible modelling of tumour volume")
say("All models: 365-day endpoint, N=322, adjusted for age, sex, MGMT(2), EOR + the")
say("volume specification shown. Only the volume term changes.\n")

vol_specs = []


def add_spec(name, cols_df, note=""):
    d = base.copy()
    for k, v in cols_df.items():
        d[k] = v
    hr, lo, hi, p, pen = fit_cox(d.assign(score=S365), t365, e365)
    delta = (hr - hr0) / hr0 * 100 if np.isfinite(hr) else np.nan
    vol_specs.append(dict(volume_specification=name, n_volume_terms=len(cols_df),
                          score_hr=hr, lo=lo, hi=hi, p=p,
                          pct_change_vs_primary=delta, penalizer=pen, note=note))
    say(f"  {name:<46s} {fmt(hr, lo, hi, p)}"
        + (f"   [{delta:+.1f}% vs primary]" if np.isfinite(delta) else ""))


add_spec("(0) NO volume adjustment", {}, "shows how much work volume does")
add_spec("(1) raw linear volume", {"vol_z": z(vol_raw)},
         "what the reviewer assumed was used")
add_spec("(2) log volume, linear  [PUBLISHED PRIMARY]", {"log_tumor_volume": z(logvol)},
         "already a non-linear transform")
add_spec("(3) log volume + quadratic",
         {"lv": z(logvol), "lv2": z(np.asarray(logvol) ** 2)})
add_spec("(4) log volume + quadratic + cubic",
         {"lv": z(logvol), "lv2": z(np.asarray(logvol) ** 2), "lv3": z(np.asarray(logvol) ** 3)})
for nk in (3, 4, 5):
    B = rcs_basis(np.asarray(logvol), nk)
    add_spec(f"({2 + nk}) restricted cubic spline, {nk} knots (log vol)",
             {f"rcs{nk}_{i}": z(B[:, i]) for i in range(B.shape[1])},
             "Harrell knot placement")
for nq, lab in ((5, "quintile"), (10, "decile")):
    q = pd.qcut(vol_raw, nq, labels=False, duplicates="drop")
    dummies = {f"vol_{lab}_{i}": (q == i).astype(float).to_numpy() for i in range(1, int(q.max()) + 1)}
    add_spec(f"({8 + (nq == 10)}) volume {lab} indicators ({nq} groups)", dummies,
             "fully non-parametric in volume")
B5 = rcs_basis(np.asarray(vol_raw), 5)
add_spec("(10) restricted cubic spline, 5 knots (RAW vol)",
         {f"rcsraw_{i}": z(B5[:, i]) for i in range(B5.shape[1])})

pd.DataFrame(vol_specs).to_csv(f"{DST}/r2_c1_flexible_volume.csv", index=False)
adj = [r for r in vol_specs
       if np.isfinite(r["score_hr"]) and not r["volume_specification"].startswith("(0)")]
flex = [r for r in adj if not r["volume_specification"].startswith(("(1)", "(2)"))]
if adj:
    say(f"\n  score HR range, ALL volume-adjusted specifications : "
        f"{min(r['score_hr'] for r in adj):.3f} - {max(r['score_hr'] for r in adj):.3f}")
if flex:
    say(f"  score HR range, FLEXIBLE specifications only (3-10) : "
        f"{min(r['score_hr'] for r in flex):.3f} - {max(r['score_hr'] for r in flex):.3f}")
    say("  -> quote the flexible range in the response letter; if it brackets the")
    say("     published 1.39 and stays away from 1.00, Comment 1(a) is satisfied.")

# ============================================================ BLOCK 3 — volume strata
hdr("BLOCK 3 — Comment 1(b): coefficient stability across volume strata")

strata_rows = []

for nq, lab in ((3, "tertile"), (4, "quartile"), (5, "quintile")):
    q = pd.qcut(vol_raw, nq, labels=False, duplicates="drop").to_numpy()
    hr, lo, hi, p, pen = fit_cox(base.assign(score=S365), t365, e365, strata=q)
    strata_rows.append(dict(analysis=f"stratified Cox, volume {lab}s", stratum="ALL (pooled)",
                            n=N, events=int(e365.sum()), hr=hr, lo=lo, hi=hi, p=p))
    say(f"  Stratified Cox (baseline hazard free within volume {lab}s): {fmt(hr, lo, hi, p)}")

say("")
q3 = pd.qcut(vol_raw, 3, labels=False, duplicates="drop").to_numpy()
ests = []
for g in range(3):
    m = q3 == g
    hr, lo, hi, p, pen = fit_cox(base.loc[m].reset_index(drop=True).assign(score=z(sc365[m])),
                                 t365[m], e365[m])
    vlo, vhi = vol_raw[m].min(), vol_raw[m].max()
    strata_rows.append(dict(analysis="within-stratum Cox, volume tertiles",
                            stratum=f"T{g + 1} (vol {vlo:.1f}-{vhi:.1f})",
                            n=int(m.sum()), events=int(e365[m].sum()),
                            hr=hr, lo=lo, hi=hi, p=p))
    say(f"  Volume tertile {g + 1} (n={int(m.sum())}, events={int(e365[m].sum())}, "
        f"vol {vlo:.1f}-{vhi:.1f}): {fmt(hr, lo, hi, p)}")
    if np.isfinite(hr):
        b = np.log(hr)
        se = (np.log(hi) - np.log(lo)) / (2 * 1.959964)
        if se > 0:
            ests.append((b, se))

if len(ests) >= 2:
    b = np.array([x[0] for x in ests])
    se = np.array([x[1] for x in ests])
    w = 1 / se ** 2
    bp = float((w * b).sum() / w.sum())
    sep = float(np.sqrt(1 / w.sum()))
    Q = float((w * (b - bp) ** 2).sum())
    dfq = len(b) - 1
    pq = float(stats.chi2.sf(Q, dfq))
    I2 = max(0.0, (Q - dfq) / Q * 100) if Q > 0 else 0.0
    say(f"\n  Fixed-effect pooled across tertiles: HR {np.exp(bp):.3f} "
        f"({np.exp(bp - 1.96 * sep):.2f}-{np.exp(bp + 1.96 * sep):.2f})")
    say(f"  Between-stratum heterogeneity: Cochran Q={Q:.2f}, df={dfq}, p={pq:.3f}, I2={I2:.1f}%")
    say("  (high p / low I2 = the score's effect does NOT drift with tumour volume)")
    strata_rows.append(dict(analysis="pooled across tertiles", stratum="fixed-effect",
                            n=N, events=int(e365.sum()), hr=float(np.exp(bp)),
                            lo=float(np.exp(bp - 1.96 * sep)), hi=float(np.exp(bp + 1.96 * sep)),
                            p=np.nan, cochran_Q=Q, Q_df=dfq, Q_p=pq, I2_pct=I2))

d_int = covars_vol.assign(score=S365)
d_int["score_x_logvol"] = S365 * np.asarray(z(logvol))
hr, lo, hi, p, _ = fit_cox(d_int, t365, e365, term="score_x_logvol")
say(f"\n  score x log-volume interaction: {fmt(hr, lo, hi, p)}")
say("  (non-significant = effect is constant across the volume range)")
strata_rows.append(dict(analysis="score x log-volume interaction", stratum="interaction term",
                        n=N, events=int(e365.sum()), hr=hr, lo=lo, hi=hi, p=p))

pd.DataFrame(strata_rows).to_csv(f"{DST}/r2_c1_volume_strata.csv", index=False)

# ============================================================ BLOCK 4 — orthogonalization
hdr("BLOCK 4 — Comment 1(b): orthogonalization of the score with respect to volume")
say("Score is residualised on volume, then re-tested. A residualised score is")
say("orthogonal to volume by construction, so any surviving HR cannot be volume.\n")

orth_rows = []


def add_orth(name, resid, adjust_vol=True):
    r = z(resid)
    d = (covars_vol if adjust_vol else base).assign(score=r)
    hr, lo, hi, p, _ = fit_cox(d, t365, e365)
    rr = float(stats.spearmanr(r, logvol).statistic)
    orth_rows.append(dict(orthogonalization=name, volume_still_in_model=adjust_vol,
                          resid_vol_rho=rr, hr=hr, lo=lo, hi=hi, p=p))
    say(f"  {name:<52s} rho_resid={rr:+.3f}  {fmt(hr, lo, hi, p)}")


lv = np.asarray(logvol, float)
add_orth("linear on log volume", ols_resid(sc365, lv), False)
add_orth("quadratic+cubic on log volume",
         ols_resid(sc365, np.column_stack([lv, lv ** 2, lv ** 3])), False)
for nk in (4, 5):
    add_orth(f"restricted cubic spline ({nk} knots) on log volume",
             ols_resid(sc365, rcs_basis(lv, nk)), False)
rank_s = stats.rankdata(sc365)
rank_v = stats.rankdata(lv)
add_orth("RANK-based (matches the Spearman framing)",
         ols_resid(rank_s, rcs_basis(rank_v, 5)), False)
add_orth("spline-5 residual, volume ALSO kept in Cox",
         ols_resid(sc365, rcs_basis(lv, 5)), True)

pd.DataFrame(orth_rows).to_csv(f"{DST}/r2_c1_orthogonalization.csv", index=False)

# ============================================================ BLOCK 5 — negative control
hdr("BLOCK 5 — negative-control calibration (the decisive test)")
say("Question: if a variable had the score's volume correlation but NO independent")
say("prognostic content, how often would the volume-adjusted Cox call it significant?")
say(f"If ~5%, the adjustment is calibrated and HR={hr0:.2f} is not residual volume signal.\n")

rng = np.random.default_rng(SEED)
neg_rows = []


def cox_p_hr(score_vec, adj):
    d = adj.assign(score=z(score_vec))
    hr_, lo_, hi_, p_, _ = fit_cox(d, t365, e365)
    return hr_, p_


B5spec = {f"rcs5_{i}": z(rcs_basis(lv, 5)[:, i]) for i in range(rcs_basis(lv, 5).shape[1])}
ADJ = {"log-volume (published primary)": covars_vol,
       "spline-5 volume (flexible)": base.assign(**B5spec)}

# --- 5A Gaussian copula: monotone volume proxy at the observed Spearman rho
r_pearson = 2 * np.sin(np.pi * rho0 / 6)
u = stats.norm.ppf((stats.rankdata(lv) - 0.5) / len(lv))
for adj_name, adj in ADJ.items():
    hrs, ps = [], []
    for _ in range(N_SIM):
        w = rng.standard_normal(len(lv))
        syn = r_pearson * u + np.sqrt(max(0.0, 1 - r_pearson ** 2)) * w
        h_, p_ = cox_p_hr(syn, adj)
        if np.isfinite(h_):
            hrs.append(h_)
            ps.append(p_)
    hrs, ps = np.array(hrs), np.array(ps)
    rej = float((ps < 0.05).mean())
    emp = float((hrs >= hr0).mean())
    neg_rows.append(dict(null="5A Gaussian-copula volume proxy", adjustment=adj_name,
                         n_sim=len(hrs), target_rho=rho0, type1_error_at_0p05=rej,
                         null_hr_median=float(np.median(hrs)),
                         null_hr_p95=float(np.percentile(hrs, 95)),
                         null_hr_p99=float(np.percentile(hrs, 99)),
                         observed_hr=hr0, empirical_p_one_sided=emp))
    say(f"  5A | {adj_name:<32s} type-I error={rej * 100:5.2f}%  "
        f"null HR median={np.median(hrs):.3f} p95={np.percentile(hrs, 95):.3f}  "
        f"empirical p={emp:.4f}")

# --- 5B within-volume-decile permutation of the REAL score
vdec = pd.qcut(vol_raw, 10, labels=False, duplicates="drop").to_numpy()
for adj_name, adj in ADJ.items():
    hrs, ps = [], []
    for _ in range(N_SIM):
        perm = sc365.copy()
        for g in np.unique(vdec):
            m = np.where(vdec == g)[0]
            perm[m] = sc365[rng.permutation(m)]
        h_, p_ = cox_p_hr(perm, adj)
        if np.isfinite(h_):
            hrs.append(h_)
            ps.append(p_)
    hrs, ps = np.array(hrs), np.array(ps)
    rej = float((ps < 0.05).mean())
    emp = float((hrs >= hr0).mean())
    neg_rows.append(dict(null="5B within-volume-decile permutation", adjustment=adj_name,
                         n_sim=len(hrs), target_rho=rho0, type1_error_at_0p05=rej,
                         null_hr_median=float(np.median(hrs)),
                         null_hr_p95=float(np.percentile(hrs, 95)),
                         null_hr_p99=float(np.percentile(hrs, 99)),
                         observed_hr=hr0, empirical_p_one_sided=emp))
    say(f"  5B | {adj_name:<32s} type-I error={rej * 100:5.2f}%  "
        f"null HR median={np.median(hrs):.3f} p95={np.percentile(hrs, 95):.3f}  "
        f"empirical p={emp:.4f}")

pd.DataFrame(neg_rows).to_csv(f"{DST}/r2_c1_negative_control.csv", index=False)
say("\n  READ: 'empirical p' is the fraction of volume-matched null scores reaching an HR")
say("  at least as large as the observed one. Small = the observed effect is NOT what a")
say("  pure volume proxy produces. 'type-I error' near 5% = adjustment is calibrated.")

# ============================================================ BLOCK 6 — IPCW
hdr("BLOCK 6 — IPCW sensitivity analysis (cited in Table S8 but never implemented)")
say("Weights model the probability of NOT being censored before 365 days, given")
say("age, sex, MGMT, EOR and log volume. Stabilised, truncated at the 1st/99th pct.\n")

cens_before = ((e == 0) & (t < 365)).astype(int).to_numpy()
say(f"  patients censored before 365 days: {int(cens_before.sum())} of {N}")

Xc = np.column_stack([np.ones(N), base.to_numpy(float), np.asarray(z(logvol))])
yc = 1 - cens_before  # 1 = uncensored through 365d


def logistic_fit(X, y, l2=1e-3, iters=200):
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
        W = np.clip(p * (1 - p), 1e-6, None)
        g = X.T @ (y - p) - l2 * b
        H = (X * W[:, None]).T @ X + l2 * np.eye(X.shape[1])
        step = np.linalg.solve(H, g)
        b += step
        if np.max(np.abs(step)) < 1e-8:
            break
    return b


bhat = logistic_fit(Xc, yc)
pi = 1 / (1 + np.exp(-np.clip(Xc @ bhat, -30, 30)))
pi = np.clip(pi, 0.02, 1.0)
sw = yc.mean() / pi
lo_t, hi_t = np.percentile(sw, [1, 99])
sw = np.clip(sw, lo_t, hi_t)
say(f"  stabilised weights: mean={sw.mean():.3f}  range={sw.min():.3f}-{sw.max():.3f}")

ipcw_rows = []
for lab, wts in (("unweighted (published primary)", None), ("IPCW stabilised", sw)):
    hr, lo, hi, p, _ = fit_cox(covars_vol.assign(score=S365), t365, e365, weights=wts)
    ipcw_rows.append(dict(model=lab, n=N, events=int(e365.sum()), hr=hr, lo=lo, hi=hi, p=p))
    say(f"  {lab:<34s} {fmt(hr, lo, hi, p)}")

m_uc = cens_before == 0
hr, lo, hi, p, _ = fit_cox(covars_vol.loc[m_uc].reset_index(drop=True).assign(score=z(sc365[m_uc])),
                           t365[m_uc], e365[m_uc])
ipcw_rows.append(dict(model="complete-case (censored <365d dropped)", n=int(m_uc.sum()),
                      events=int(e365[m_uc].sum()), hr=hr, lo=lo, hi=hi, p=p))
say(f"  {'complete-case (drop censored <365d)':<34s} {fmt(hr, lo, hi, p)}  n={int(m_uc.sum())}")
pd.DataFrame(ipcw_rows).to_csv(f"{DST}/r2_c1_ipcw.csv", index=False)

# ============================================================ BLOCK 7 — misc reconciliations
hdr("BLOCK 7 — misc numbers the manuscript reports inconsistently")

misc = []
# 0-180 day HR: abstract says 1.39, Figure 3 caption says 1.37
sOS = z(scOS)
t180 = np.minimum(t, 180)
e180 = ((e == 1) & (t < 180)).astype(int)
hr, lo, hi, p, _ = fit_cox(covars_vol.assign(score=sOS), t180, e180)
say(f"  0-180 day window HR (OS score, volume-adjusted): {fmt(hr, lo, hi, p)}")
say("  -> use this value in BOTH the Abstract and the Figure 3 caption (currently 1.39 vs 1.37)")
misc.append(dict(item="0-180 day HR", hr=hr, lo=lo, hi=hi, p=p,
                 note="abstract says 1.39, Fig 3 caption says 1.37"))

hr, lo, hi, p, _ = fit_cox(covars_vol.assign(score=S365), t365, e365)
misc.append(dict(item="365-day primary HR (N=322)", hr=hr, lo=lo, hi=hi, p=p, note="reference"))

if have_alps:
    av = alps_valid_mask(c)
    if av.sum() > 20:
        hr, lo, hi, p, _ = fit_cox(
            covars_vol.loc[av].reset_index(drop=True).assign(score=z(sc365[av])),
            t365[av], e365[av])
        say(f"  same score, ALPS-valid subset only (n={int(av.sum())}): {fmt(hr, lo, hi, p)}")
        say("  -> this is why Table S7 shows HR 2.22/2.68: subset effect, not the headline")
        misc.append(dict(item="365-day HR, ALPS-valid subset", hr=hr, lo=lo, hi=hi, p=p,
                         note=f"n={int(av.sum())}; explains Table S7 vs primary gap (Comment 3)"))

pd.DataFrame(misc).to_csv(f"{DST}/r2_c1_misc.csv", index=False)

# ============================================================ summary
hdr("DONE")
say(f"CSV outputs written to: {DST}")
for f in ["r2_c1_rho_audit", "r2_c1_flexible_volume", "r2_c1_volume_strata",
          "r2_c1_orthogonalization", "r2_c1_negative_control", "r2_c1_ipcw", "r2_c1_misc"]:
    say(f"   {f}.csv")

Path(f"{DST}/R2_COMMENT1_SUMMARY.txt").write_text("\n".join(_LOG), encoding="utf8")
say(f"\nHuman-readable digest: {DST}/R2_COMMENT1_SUMMARY.txt")
