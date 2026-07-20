#!/usr/bin/env python3
"""
Supplementary analyses on the N=322 primary ASL cohort.

  (1) TABLE S6  full score (top-10 of the 26-feature family) vs the volume-robust
                ZoneEntropy-only subset (top-6 of 13), in-sample / OOF / OOF volume-adjusted.
  (2) NON-LINEARITY  quadratic-term LRT vs linear for age and the score, primary model.
  (3) TABLE S8  baseline characteristics, included vs excluded, at each exclusion step under the
                revised flow in which the primary ASL analysis no longer requires valid DTI-ALPS.
                Adds the 322 -> 110 ALPS-QC comparison, which matters now that N=110 is a
                secondary subgroup rather than the primary cohort: readers need to know whether
                the ALPS-valid subset is representative of the cohort the primary result comes from.

NOT COVERED HERE — Table S7 (resolution and normalization sensitivity) cannot be recomputed at
N=322: section7_coarse3mm_family.csv and section7_nonorm_family.csv contain only 107 patients,
because the coarse-resampled and non-normalized features were re-extracted for the old primary
cohort only. Extending them to 322 requires a fresh PyRadiomics extraction over the raw imaging.
Report Table S7 as an N=110 sensitivity analysis, labelled as such.

OUTPUT  oof_n322_table_S6.csv, oof_n322_nonlinearity.csv, oof_n322_table_S8.csv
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
TIME = "clinical_OS"; EV = "clinical_1-dead 0-alive"
VOLCOL = "asl__original_shape_MeshVolume"
N_SEEDS = 20; N_SPLITS = 5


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
fam_all = [c for c in allcols if c.startswith("asl__") and
           (c.endswith("glszm_ZoneEntropy") or c.endswith("glszm_GrayLevelNonUniformity"))]
fam_ze = [c for c in fam_all if c.endswith("glszm_ZoneEntropy")]

meta = ["sample_id", "alps_status", "alps", "clinical_IDH", "clinical_WHO CNS Grade", "clinical_EOR",
        "clinical_Age at MRI", "clinical_Sex", "clinical_MGMT status", TIME, EV, VOLCOL]
df = pd.read_csv(FSL, usecols=sorted(set(meta) | set(fam_all)), low_memory=False)
for cc in ["clinical_WHO CNS Grade", TIME, EV, "alps", VOLCOL]:
    df[cc] = pd.to_numeric(df[cc], errors="coerce")

idh_g4 = df["clinical_IDH"].astype(str).str.lower().eq("wildtype") & df["clinical_WHO CNS Grade"].eq(4)
osv = df[TIME].notna() & df[EV].isin([0, 1])
eor_ok = df["clinical_EOR"].astype(str).str.upper().isin(["GTR", "STR"])
alps_ok = df["alps_status"].eq("success") & df["alps"].notna()

c = df.loc[idh_g4 & osv & eor_ok].copy().reset_index(drop=True)
t = pd.to_numeric(c[TIME]); e = pd.to_numeric(c[EV]).astype(int)
t365 = np.minimum(t, 365); e365 = ((e == 1) & (t < 365)).astype(int)
print(f"N={len(c)} deaths={int(e.sum())} 365-day events={int(e365.sum())}")

F = {col: pd.to_numeric(c[col], errors="coerce").to_numpy(float) for col in fam_all}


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


def oof_score(pool, dur, evt, top_k):
    n = len(c); acc = np.zeros(n); cnt = np.zeros(n)
    tv, ev = np.asarray(dur, float), np.asarray(evt, int)
    for seed in range(N_SEEDS):
        for tr, te in StratifiedKFold(N_SPLITS, shuffle=True, random_state=seed).split(np.zeros(n), ev):
            zsc = {col: _cox_absz(tv[tr], ev[tr],
                                  np.where(np.isfinite(F[col][tr]), F[col][tr],
                                           np.nanmedian(F[col][tr]))) for col in pool}
            sel = sorted(pool, key=lambda k: zsc[k], reverse=True)[:top_k]
            cols = []
            for col in sel:
                trv = F[col][tr]; med = np.nanmedian(trv)
                trf = np.where(np.isfinite(trv), trv, med)
                mu, sd = trf.mean(), trf.std(ddof=0); sd = sd if sd > 0 else 1.0
                tev = F[col][te]
                cols.append((np.where(np.isfinite(tev), tev, med) - mu) / sd)
            acc[te] += np.mean(np.vstack(cols), axis=0); cnt[te] += 1
    return acc / np.maximum(cnt, 1)


def insample_score(pool, dur, evt, top_k):
    tv, ev = np.asarray(dur, float), np.asarray(evt, int)
    vals, zsc = {}, {}
    for col in pool:
        v = F[col].copy(); med = np.nanmedian(v)
        v = np.where(np.isfinite(v), v, med); vals[col] = v
        zsc[col] = _cox_absz(tv, ev, v)
    sel = sorted(pool, key=lambda k: zsc[k], reverse=True)[:top_k]
    return np.mean(np.vstack([z(vals[col]) for col in sel]), axis=0)


def fit(d, dur, evt, term="score"):
    cph = CoxPHFitter().fit(d.assign(T=np.asarray(dur, float), E=np.asarray(evt, int)), "T", "E")
    s = cph.summary.loc[term]
    return (float(s["exp(coef)"]), float(s["exp(coef) lower 95%"]),
            float(s["exp(coef) upper 95%"]), float(s["p"]))


def fmt(x):
    return f"{x[0]:.2f} ({x[1]:.2f}–{x[2]:.2f}), p={x[3]:.3f}" if x[3] >= 0.001 else \
           f"{x[0]:.2f} ({x[1]:.2f}–{x[2]:.2f}), p<0.001"


# ================================================================= (1) TABLE S6
print("\n" + "=" * 74 + "\nTABLE S6 — full score vs volume-robust subset (N=322)\n" + "=" * 74)
s6 = []
for sname, pool, k in [("Full (top-10 of 26)", fam_all, 10),
                       ("Volume-robust (top-6 ZoneEntropy)", fam_ze, 6)]:
    for aname, dur, evt in [("Overall", t, e), ("365-day", t365, e365)]:
        sc_o = oof_score(pool, dur, evt, k)
        sc_i = insample_score(pool, dur, evt, k)
        d_i = fit(base.assign(score=z(sc_i)), dur, evt)
        d_o = fit(base.assign(score=z(sc_o)), dur, evt)
        d_v = fit(covars_vol.assign(score=z(sc_o)), dur, evt)
        rho = stats.spearmanr(sc_o, logvol).statistic
        print(f"\n  {sname} | {aname}")
        print(f"     in-sample        : {fmt(d_i)}")
        print(f"     OOF              : {fmt(d_o)}")
        print(f"     OOF vol-adjusted : {fmt(d_v)}   rho_vol={rho:.3f}")
        s6.append(dict(score=sname, analysis=aname, in_sample=fmt(d_i), pooled_OOF=fmt(d_o),
                       oof_volume_adjusted=fmt(d_v), score_vol_spearman=round(rho, 3)))
pd.DataFrame(s6).to_csv(f"{DST}/oof_n322_table_S6.csv", index=False)

# ================================================================= (2) NON-LINEARITY
print("\n" + "=" * 74 + "\nNON-LINEARITY LRT (primary volume-adjusted model, N=322)\n" + "=" * 74)
sc_os = oof_score(fam_all, t, e, 10)
lin = covars_vol.assign(score=z(sc_os))


def loglik(d):
    return CoxPHFitter(penalizer=0.0).fit(d.assign(T=t.values, E=e.values), "T", "E").log_likelihood_


nl = []
for var in ["age_z", "score"]:
    ll0 = loglik(lin)
    ll1 = loglik(lin.assign(**{f"{var}_sq": lin[var] ** 2}))
    lr = 2 * (ll1 - ll0); p = float(stats.chi2.sf(lr, 1))
    verdict = "Linear assumption reasonable" if p > 0.05 else "Evidence of non-linearity"
    print(f"   {var:8s}: chi2={lr:.3f}, p={p:.3f}  -> {verdict}")
    nl.append(dict(predictor=var, chi2=round(lr, 3), p=round(p, 3), conclusion=verdict))
pd.DataFrame(nl).to_csv(f"{DST}/oof_n322_nonlinearity.csv", index=False)

# ================================================================= (3) TABLE S8
print("\n" + "=" * 74 + "\nTABLE S8 — baseline characteristics, included vs excluded\n" + "=" * 74)


def describe(mask_in, mask_out, label):
    out = []
    a, b = df.loc[mask_in], df.loc[mask_out]
    age_a = pd.to_numeric(a["clinical_Age at MRI"], errors="coerce").dropna()
    age_b = pd.to_numeric(b["clinical_Age at MRI"], errors="coerce").dropna()
    p_age = float(stats.mannwhitneyu(age_a, age_b).pvalue) if len(age_b) else np.nan
    out.append(dict(comparison=label, variable="Age, median [IQR]",
                    included=f"{age_a.median():.0f} [{age_a.quantile(.25):.0f}–{age_a.quantile(.75):.0f}]",
                    excluded=f"{age_b.median():.0f} [{age_b.quantile(.25):.0f}–{age_b.quantile(.75):.0f}]"
                    if len(age_b) else "—", p=round(p_age, 3)))
    for var, col, pos in [("Male sex, n (%)", "clinical_Sex", lambda s: s.astype(str).str.upper().eq("M")),
                          ("MGMT methylated, n (%)", "clinical_MGMT status",
                           lambda s: s.astype(str).str.lower().eq("positive")),
                          ("GTR, n (%)", "clinical_EOR", lambda s: s.astype(str).str.upper().eq("GTR"))]:
        ka, na = int(pos(a[col]).sum()), len(a)
        kb, nb = int(pos(b[col]).sum()), len(b)
        if nb:
            tab = [[ka, na - ka], [kb, nb - kb]]
            p = float(stats.fisher_exact(tab)[1]) if min(min(r) for r in tab) < 5 else \
                float(stats.chi2_contingency(tab)[1])
        else:
            p = np.nan
        out.append(dict(comparison=label, variable=var,
                        included=f"{ka} ({100*ka/na:.1f}%)",
                        excluded=f"{kb} ({100*kb/nb:.1f}%)" if nb else "—", p=round(p, 3)))
    return out


rows = []
rows += describe(idh_g4 & osv & eor_ok, idh_g4 & osv & ~eor_ok,
                 "363 → 322: GTR/STR restriction")
rows += describe(idh_g4 & osv & eor_ok & (df[TIME] >= 365) | (idh_g4 & osv & eor_ok & (df[EV] == 1)),
                 idh_g4 & osv & eor_ok & (df[TIME] < 365) & (df[EV] == 0),
                 "322 → 259: known 12-month status (classification only)")
rows += describe(idh_g4 & osv & eor_ok & alps_ok, idh_g4 & osv & eor_ok & ~alps_ok,
                 "322 → 110: DTI-ALPS QC (secondary ALPS analyses only)")
tab = pd.DataFrame(rows)
print(tab.to_string(index=False))
tab.to_csv(f"{DST}/oof_n322_table_S8.csv", index=False)

print("\nSaved oof_n322_table_S6.csv, oof_n322_nonlinearity.csv, oof_n322_table_S8.csv")
