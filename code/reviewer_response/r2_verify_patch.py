#!/usr/bin/env python3
"""
R2 VERIFICATION PATCH — three checks before any of this goes into the manuscript.

Run AFTER r2_volume_independence.py. Self-contained (rebuilds the same out-of-fold
score, ~5-8 min). Same conventions as oof_n322_full_asl_cohort.py.

CHECK 1  ALPS mask bug. The real alps_status levels are 'success' /
         'not_in_tumor_aware_alps_cohort'; the original mask looked for 'valid'/'pass'
         and selected n=0. Fixed here. Gives the ALPS-subset score-volume rho, which is
         the likeliest source of the manuscript's legacy "0.78-0.79" (reviewer Comment 2).

CHECK 2  Was the raw-volume 5-knot spline attenuation (HR 1.205, p=0.318) REAL, or an
         artifact of lifelines' penalizer? fit_cox() retries with penalizer 0.01 then 0.1
         on non-convergence, and lifelines penalizes EVERY coefficient including `score` —
         so a shrunk score HR may just be ridge shrinkage, not residual volume signal.
         Cubed raw volume is ~1e16 before z-scoring, so non-convergence is very plausible.
         This refits with penalizer forced to 0, reports the penalizer actually used for
         every spec, and refits on standardized-then-splined raw volume as a conditioning
         control.

CHECK 3  IPCW variance. Reported IPCW HR 1.397 (1.17-1.66), p=0.00016 vs unweighted
         1.389 (1.07-1.81), p=0.015. Same N, same point estimate, weights ~1.0 — a CI that
         much NARROWER is not credible from reweighting and suggests the weights were
         treated as frequency weights (inflating effective N) rather than sampling weights.
         This compares robust vs naive SE and adds a patient-level bootstrap CI, which is
         the number to actually report.

OUTPUT  r2_c1_verify_patch.csv  +  R2_VERIFY_PATCH.txt
"""
from pathlib import Path
import os, sys, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from scipy import optimize, stats
from sklearn.model_selection import StratifiedKFold
from lifelines import CoxPHFitter

PROJ = os.environ.get("UCSF_PROJECT_ROOT", str(Path(__file__).resolve().parents[2]))
FSL = os.environ.get("UCSF_STUDY_DATA_PATH",
                     f"{PROJ}/radiomics_outputs/study_tables/fsl_alps_sensitivity/"
                     f"ucsf_full_study_radiomics_clinical_fsl_alps.csv.gz")
DST = f"{PROJ}/radiomics_outputs/study_tables/reviewer_response"
Path(DST).mkdir(parents=True, exist_ok=True)
TIME, EV = "clinical_OS", "clinical_1-dead 0-alive"
VOLCOL = "asl__original_shape_MeshVolume"
TOP_K, N_REPEATS, N_BOOT, SEED = 10, 20, 500, 20260801

_L = []
def say(m=""):
    print(m, flush=True); _L.append(str(m))
def hdr(t):
    say("\n" + "=" * 78); say(t); say("=" * 78)


def _cox_absz(t, e, x):
    m = np.isfinite(x) & (t > 0); x, tt, ee = x[m], t[m], e[m].astype(int)
    if x.std() <= 1e-12 or ee.sum() == 0: return 0.0
    x = (x - x.mean()) / x.std(); o = np.argsort(-tt); x, ee = x[o], ee[o]
    def nll(b):
        eta = np.clip(x * b[0], -50, 50); ex = np.exp(eta)
        r0 = np.cumsum(ex); rx = np.cumsum(ex * x); em = ee == 1
        return (-(eta[em].sum() - np.log(r0[em]).sum()) + 0.5e-6 * b[0] ** 2,
                np.array([-(x[em].sum() - (rx[em] / r0[em]).sum()) + 1e-6 * b[0]]))
    r = optimize.minimize(lambda b: nll(b)[0], np.zeros(1), jac=lambda b: nll(b)[1],
                          method="BFGS", options={"maxiter": 200, "gtol": 1e-5})
    se = float(np.sqrt(np.diag(np.asarray(r.hess_inv)))[0])
    return abs(float(r.x[0]) / se) if se > 0 else 0.0

def z(v):
    v = np.asarray(v, float); sd = v.std(ddof=0); return (v - v.mean()) / (sd if sd > 0 else 1.0)
def zs(s):
    v = pd.to_numeric(s, errors="coerce"); return z(v.fillna(v.median()))

def rcs_basis(x, n_knots=5):
    x = np.asarray(x, float)
    pct = {3: [10, 50, 90], 4: [5, 35, 65, 95], 5: [5, 27.5, 50, 72.5, 95]}[n_knots]
    k = np.unique(np.percentile(x, pct))
    if len(k) < 3: return x.reshape(-1, 1)
    kk = len(k); den = (k[-1] - k[0]) ** 2; cols = [x]
    cube = lambda v: np.maximum(v, 0.0) ** 3
    for j in range(kk - 2):
        cols.append((cube(x - k[j])
                     - cube(x - k[kk - 2]) * (k[kk - 1] - k[j]) / (k[kk - 1] - k[kk - 2])
                     + cube(x - k[kk - 1]) * (k[kk - 2] - k[j]) / (k[kk - 1] - k[kk - 2])) / den)
    return np.column_stack(cols)

if not Path(FSL).exists():
    say(f"FATAL: study table not found at {FSL}"); sys.exit(2)

allcols = pd.read_csv(FSL, nrows=0).columns.tolist()
POOL_A = [c for c in allcols if c.startswith("asl__") and "_shape_" not in c
          and (c.endswith("glszm_ZoneEntropy") or c.endswith("glszm_GrayLevelNonUniformity"))]
meta = ["sample_id", "clinical_IDH", "clinical_WHO CNS Grade", "clinical_EOR",
        "clinical_Age at MRI", "clinical_Sex", "clinical_MGMT status", TIME, EV, VOLCOL]
if "alps_status" in allcols: meta.append("alps_status")
df = pd.read_csv(FSL, usecols=sorted(set(meta) | set(POOL_A)), low_memory=False)
for cc in ["clinical_WHO CNS Grade", TIME, EV, VOLCOL]:
    df[cc] = pd.to_numeric(df[cc], errors="coerce")
c = df.loc[df["clinical_IDH"].astype(str).str.lower().eq("wildtype")
           & df["clinical_WHO CNS Grade"].eq(4)
           & df[TIME].notna() & df[EV].isin([0, 1])
           & df["clinical_EOR"].astype(str).str.upper().isin(["GTR", "STR"])].copy().reset_index(drop=True)
t = pd.to_numeric(c[TIME]); e = pd.to_numeric(c[EV]).astype(int)
t365 = np.minimum(t, 365); e365 = ((e == 1) & (t < 365)).astype(int)
N = len(c)
base = pd.DataFrame({
    "age_z": zs(c["clinical_Age at MRI"]),
    "sex_male": c["clinical_Sex"].astype(str).str.upper().eq("M").astype(float),
    "mgmt_positive": c["clinical_MGMT status"].astype(str).str.lower().eq("positive").astype(float),
    "mgmt_unknown": (~c["clinical_MGMT status"].astype(str).str.lower()
                     .isin(["positive", "negative"])).astype(float),
    "eor_gtr": c["clinical_EOR"].astype(str).str.upper().eq("GTR").astype(float)})
vol_raw = pd.to_numeric(c[VOLCOL], errors="coerce"); vol_raw = vol_raw.fillna(vol_raw.median())
logvol = np.log1p(vol_raw); lv = np.asarray(logvol, float)
covars_vol = base.assign(log_tumor_volume=z(logvol))
F = {col: pd.to_numeric(c[col], errors="coerce").to_numpy(float) for col in POOL_A}

def oof_score(pool, dur, evt, n_seeds):
    n = len(c); acc = np.zeros(n); cnt = np.zeros(n)
    tv, ev = np.asarray(dur, float), np.asarray(evt, int)
    for seed in range(n_seeds):
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(np.zeros(n), ev):
            sc = {}
            for col in pool:
                v = F[col][tr]
                if not np.isfinite(v).any(): sc[col] = 0.0; continue
                med = np.nanmedian(v)
                sc[col] = _cox_absz(tv[tr], ev[tr], np.where(np.isfinite(v), v, med))
            cols = []
            for col in sorted(pool, key=lambda k: sc[k], reverse=True)[:TOP_K]:
                trv = F[col][tr]; med = np.nanmedian(trv)
                trf = np.where(np.isfinite(trv), trv, med)
                mu, sd = trf.mean(), trf.std(ddof=0); sd = sd if sd > 0 else 1.0
                cols.append((np.where(np.isfinite(F[col][te]), F[col][te], med) - mu) / sd)
            acc[te] += np.mean(np.vstack(cols), axis=0); cnt[te] += 1
    return acc / np.maximum(cnt, 1)

hdr("rebuilding the primary out-of-fold score (must reproduce HR 1.389 / rho 0.843)")
sc365 = oof_score(POOL_A, t365, e365, N_REPEATS); S = z(sc365)
cph = CoxPHFitter().fit(covars_vol.assign(score=S, T=t365.astype(float), E=e365.astype(int)), "T", "E")
s0 = cph.summary.loc["score"]
HR0 = float(s0["exp(coef)"]); rho0 = float(stats.spearmanr(sc365, logvol).statistic)
say(f"N={N}  events365={int(e365.sum())}  HR={HR0:.3f}  rho={rho0:.3f}")
say("ANCHOR OK" if abs(HR0 - 1.389) < 0.02 and abs(rho0 - 0.843) < 0.01 else "*** ANCHOR MISMATCH ***")

rows = []

# ---------------------------------------------------------------- CHECK 1
hdr("CHECK 1 — ALPS mask fixed (reviewer Comment 2)")
if "alps_status" in c.columns:
    lev = c["alps_status"].astype(str).str.lower().str.strip()
    say("levels: " + ", ".join(f"{k!r}={v}" for k, v in lev.value_counts().items()))
    av = lev.isin(["success", "ok", "pass", "passed", "valid", "included"]).to_numpy()
    say(f"ALPS-valid n={int(av.sum())} (manuscript says 110)")
    for lab, arr in [("365-day score", sc365)]:
        for mlab, m in [("ALPS-valid subset", av), ("ALPS-excluded", ~av)]:
            r = float(stats.spearmanr(arr[m], vol_raw[m]).statistic)
            say(f"  rho({lab}, volume) in {mlab:<20s} n={int(m.sum()):<4d} rho={r:.3f}")
            rows.append(dict(check="1 ALPS rho", item=f"{lab} | {mlab}", n=int(m.sum()), value=r))
    say("\n-> If a row here is ~0.78-0.79, that is where the manuscript's legacy value came")
    say("   from, and Comment 2 is answered by naming the cohort, not by changing a digit.")
else:
    say("no alps_status column")

# ---------------------------------------------------------------- CHECK 2
hdr("CHECK 2 — was the raw-volume spline attenuation a penalizer artifact?")
say("lifelines' penalizer shrinks EVERY coefficient, including `score`. If spec (10)")
say("only converged at penalizer=0.1, its HR 1.205 is ridge shrinkage, not confounding.\n")

def fit_report(name, voldict, penalizers=(0.0, 0.01, 0.1)):
    d = base.copy()
    for k, v in voldict.items(): d[k] = v
    d = d.assign(score=S, T=t365.astype(float), E=e365.astype(int))
    for pen in penalizers:
        try:
            f = CoxPHFitter(penalizer=pen).fit(d, "T", "E")
            s = f.summary.loc["score"]
            hr, lo, hi, p = (float(s["exp(coef)"]), float(s["exp(coef) lower 95%"]),
                             float(s["exp(coef) upper 95%"]), float(s["p"]))
            say(f"  {name:<44s} pen={pen:<5g} HR {hr:.3f} ({lo:.2f}-{hi:.2f}) p={p:.4g}")
            rows.append(dict(check="2 penalizer", item=name, n=pen, value=hr,
                             lo=lo, hi=hi, p=p, converged=True))
        except Exception as ex:
            say(f"  {name:<44s} pen={pen:<5g} FAILED: {type(ex).__name__}")
            rows.append(dict(check="2 penalizer", item=name, n=pen, value=np.nan, converged=False))

fit_report("(2) log volume linear [PRIMARY]", {"lv": z(logvol)})
B5log = rcs_basis(lv, 5)
fit_report("(7) RCS-5 on LOG volume", {f"a{i}": z(B5log[:, i]) for i in range(B5log.shape[1])})
B5raw = rcs_basis(np.asarray(vol_raw, float), 5)
fit_report("(10) RCS-5 on RAW volume  <-- the outlier",
           {f"b{i}": z(B5raw[:, i]) for i in range(B5raw.shape[1])})
B5std = rcs_basis(np.asarray(z(vol_raw), float), 5)
fit_report("(10c) RCS-5 on STANDARDIZED raw volume",
           {f"d{i}": z(B5std[:, i]) for i in range(B5std.shape[1])})
say("\n  condition numbers of the volume design block:")
for lab, B in [("log", B5log), ("raw", B5raw), ("std-raw", B5std)]:
    Bz = np.column_stack([z(B[:, i]) for i in range(B.shape[1])])
    cn = float(np.linalg.cond(np.column_stack([np.ones(len(Bz)), Bz])))
    say(f"    {lab:<8s} cond={cn:.3e}" + ("   <-- ill-conditioned" if cn > 1e4 else ""))
    rows.append(dict(check="2 condition", item=lab, value=cn))
say("\n-> If (10) only fits at pen=0.1, or cond(raw) is huge while (10c) stays significant,")
say("   the attenuation is numerical, and you report it as such rather than as a caveat.")

# ---------------------------------------------------------------- CHECK 3
hdr("CHECK 3 — IPCW variance (reported CI looked implausibly narrow)")
cens = ((e == 0) & (t < 365)).astype(int).to_numpy()
Xc = np.column_stack([np.ones(N), base.to_numpy(float), np.asarray(z(logvol))])
yc = 1 - cens
def logistic_fit(X, y, l2=1e-3, iters=200):
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
        W = np.clip(p * (1 - p), 1e-6, None)
        st = np.linalg.solve((X * W[:, None]).T @ X + l2 * np.eye(X.shape[1]),
                             X.T @ (y - p) - l2 * b)
        b += st
        if np.max(np.abs(st)) < 1e-8: break
    return b
pi = np.clip(1 / (1 + np.exp(-np.clip(Xc @ logistic_fit(Xc, yc), -30, 30))), 0.02, 1.0)
sw = yc.mean() / pi; sw = np.clip(sw, *np.percentile(sw, [1, 99]))
say(f"stabilised weights mean={sw.mean():.4f} range={sw.min():.3f}-{sw.max():.3f}\n")
for lab, rob in [("IPCW, robust=True  (sandwich SE)", True),
                 ("IPCW, robust=False (naive/freq-weight SE)", False)]:
    d = covars_vol.assign(score=S, T=t365.astype(float), E=e365.astype(int), _w=sw)
    f = CoxPHFitter().fit(d, "T", "E", weights_col="_w", robust=rob)
    s = f.summary.loc["score"]
    say(f"  {lab:<44s} HR {float(s['exp(coef)']):.3f} "
        f"({float(s['exp(coef) lower 95%']):.2f}-{float(s['exp(coef) upper 95%']):.2f}) "
        f"p={float(s['p']):.4g}")
    rows.append(dict(check="3 ipcw", item=lab, value=float(s["exp(coef)"]),
                     lo=float(s["exp(coef) lower 95%"]), hi=float(s["exp(coef) upper 95%"]),
                     p=float(s["p"])))
rng = np.random.default_rng(SEED); bs = []
for _ in range(N_BOOT):
    idx = rng.integers(0, N, N)
    try:
        yb = yc[idx]
        pib = np.clip(1 / (1 + np.exp(-np.clip(Xc[idx] @ logistic_fit(Xc[idx], yb), -30, 30))), .02, 1)
        wb = yb.mean() / pib; wb = np.clip(wb, *np.percentile(wb, [1, 99]))
        db = covars_vol.iloc[idx].reset_index(drop=True).assign(
            score=S[idx], T=np.asarray(t365)[idx].astype(float),
            E=np.asarray(e365)[idx].astype(int), _w=wb)
        bs.append(float(CoxPHFitter(penalizer=0.01).fit(db, "T", "E", weights_col="_w")
                        .summary.loc["score", "exp(coef)"]))
    except Exception:
        continue
if bs:
    blo, bhi = np.percentile(bs, [2.5, 97.5])
    say(f"\n  BOOTSTRAP IPCW HR ({len(bs)} reps): median {np.median(bs):.3f} "
        f"95% CI {blo:.2f}-{bhi:.2f}")
    say("  -> REPORT THIS CI. If it is close to the unweighted 1.07-1.81, the robust")
    say("     sandwich CI was fine; if the robust CI was much narrower, it was wrong.")
    rows.append(dict(check="3 ipcw", item="bootstrap percentile CI",
                     value=float(np.median(bs)), lo=float(blo), hi=float(bhi), n=len(bs)))

pd.DataFrame(rows).to_csv(f"{DST}/r2_c1_verify_patch.csv", index=False)
Path(f"{DST}/R2_VERIFY_PATCH.txt").write_text("\n".join(_L), encoding="utf8")
hdr("DONE"); say(f"{DST}/r2_c1_verify_patch.csv  +  R2_VERIFY_PATCH.txt")
