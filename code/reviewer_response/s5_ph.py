"""TABLE S5 — Schoenfeld PH (per covariate + global) and non-linearity LRT on FINAL N=110 (FSL).

!! NOT LEAKAGE-FREE — the `score` tested here uses the globally hard-coded FIXED10 set with
!! FULL-COHORT z-scoring, and the model is not volume-adjusted. The corrected Schoenfeld PH tests,
!! run on the genuinely leakage-free out-of-fold score with volume adjustment, are produced by
!! oof_leakage_free_survival.py (output: oof_corrected_schoenfeld_ph.csv)."""
from pathlib import Path
import os
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from lifelines import CoxPHFitter
from lifelines.statistics import proportional_hazard_test
from scipy import stats

PROJ = os.environ.get("UCSF_PROJECT_ROOT", str(Path(__file__).resolve().parents[2]))
FSL=f"{PROJ}/radiomics_outputs/study_tables/fsl_alps_sensitivity/ucsf_full_study_radiomics_clinical_fsl_alps.csv.gz"
TIME="clinical_OS"; EV="clinical_1-dead 0-alive"
FIXED10=["asl__original_glszm_ZoneEntropy","asl__log-sigma-1-0-mm-3D_glszm_ZoneEntropy",
 "asl__log-sigma-2-0-mm-3D_glszm_ZoneEntropy","asl__log-sigma-3-0-mm-3D_glszm_ZoneEntropy",
 "asl__wavelet-LHL_glszm_ZoneEntropy","asl__wavelet-LLH_glszm_ZoneEntropy",
 "asl__log-sigma-1-0-mm-3D_glszm_GrayLevelNonUniformity","asl__log-sigma-2-0-mm-3D_glszm_GrayLevelNonUniformity",
 "asl__log-sigma-3-0-mm-3D_glszm_GrayLevelNonUniformity","asl__wavelet-LHL_glszm_GrayLevelNonUniformity"]
def zt(s):
    v=pd.to_numeric(s,errors="coerce"); med=v.median(); f=v.fillna(med); sd=f.std(ddof=0)
    return f*0 if (not np.isfinite(sd) or sd==0) else (f-f.mean())/sd

cols=pd.read_csv(FSL,nrows=0).columns.tolist()
use=["sample_id","alps_status","alps","clinical_IDH","clinical_WHO CNS Grade","clinical_EOR","clinical_Age at MRI","clinical_Sex","clinical_MGMT status",TIME,EV]+FIXED10
df=pd.read_csv(FSL,usecols=use,low_memory=False)
for cc in ["clinical_WHO CNS Grade",TIME,EV,"alps"]: df[cc]=pd.to_numeric(df[cc],errors="coerce")
idh=df["clinical_IDH"].astype(str).str.lower().eq("wildtype")&df["clinical_WHO CNS Grade"].eq(4)
av=df["alps_status"].eq("success")&df["alps"].notna(); osv=df[TIME].notna()&df[EV].isin([0,1])
eor=df["clinical_EOR"].astype(str).str.upper()
c=df.loc[idh&av&osv&eor.isin(["GTR","STR"])].copy().reset_index(drop=True)
D=pd.DataFrame({
 "score":pd.Series(pd.DataFrame({f:zt(c[f]) for f in FIXED10}).mean(axis=1)),
 "age_z":zt(c["clinical_Age at MRI"]),
 "sex_male":c["clinical_Sex"].astype(str).str.upper().eq("M").astype(float),
 "mgmt_positive":c["clinical_MGMT status"].astype(str).str.lower().eq("positive").astype(float),
 "mgmt_unknown":(~c["clinical_MGMT status"].astype(str).str.lower().isin(["positive","negative"])).astype(float),
 "eor_gtr":c["clinical_EOR"].astype(str).str.upper().eq("GTR").astype(float),
 "low_alps_z":-zt(c["alps"]),
})
t=pd.to_numeric(c[TIME]); e=pd.to_numeric(c[EV]).astype(int)
print(f"N={len(c)}  overall events={int(e.sum())}  365d events={int(((e==1)&(t<365)).sum())}")

def ph_table(covs, add_interaction, label, admin365):
    d=covs.copy()
    if add_interaction: d=d.assign(het_x_lowalps=covs["score"]*covs["low_alps_z"])
    tt=np.minimum(t,365) if admin365 else t.copy()
    ee=(((e==1)&(t<365)).astype(int)) if admin365 else e.copy()
    d=d.assign(T=tt.values,E=ee.values)
    cph=CoxPHFitter(penalizer=0.05).fit(d,"T","E")
    res=proportional_hazard_test(cph,d,time_transform="rank")
    s=res.summary  # per-covariate
    out={row:float(s.loc[row,"p"]) for row in s.index}
    # global: combine per-covariate chi2 (sum of test_statistic, df = #covariates)
    chi=float(s["test_statistic"].sum()); dfree=len(s); gp=float(stats.chi2.sf(chi,dfree))
    print(f"\n=== {label} ===")
    for k in ["score","age_z","sex_male","mgmt_positive","mgmt_unknown","eor_gtr","low_alps_z"]+(["het_x_lowalps"] if add_interaction else []):
        if k in out: print(f"   Schoenfeld p [{k:14s}] = {out[k]:.3f}")
    print(f"   GLOBAL Schoenfeld chi2={chi:.2f} df={dfree} p={gp:.3f}")
    return out,gp

base=["score","age_z","sex_male","mgmt_positive","mgmt_unknown","eor_gtr","low_alps_z"]
po,pg=ph_table(D[base],False,"PRIMARY MODEL — overall follow-up",False)
so,sg=ph_table(D[base],False,"365-DAY WINDOW MODEL (admin-censored at 365)",True)
io,ig=ph_table(D[base],True,"INTERACTION MODEL (het x low-ALPS) — overall",False)
io3,ig3=ph_table(D[base],True,"INTERACTION MODEL (het x low-ALPS) — 365-day",True)

# ---- non-linearity: quadratic LRT vs linear (overall model) ----
def loglik(d):
    cph=CoxPHFitter(penalizer=0.0).fit(d.assign(T=t.values,E=e.values),"T","E"); return cph.log_likelihood_
print("\n=== NON-LINEARITY (quadratic-term LRT vs linear, overall model) ===")
nl={}
for var in ["age_z","score"]:
    lin=D[base].copy(); qd=lin.assign(**{f"{var}_sq":lin[var]**2})
    ll0=loglik(lin); ll1=loglik(qd); lr=2*(ll1-ll0); p=float(stats.chi2.sf(lr,1)); nl[var]=(lr,p)
    print(f"   {var:8s}: LRT chi2={lr:.3f}, p={p:.3f}  -> {'linear OK' if p>0.05 else 'non-linear'}")

# ---- save tidy CSV ----
lbl={"score":"ASL heterogeneity score","age_z":"Age at MRI","sex_male":"Sex (male)",
 "mgmt_positive":"MGMT positive","mgmt_unknown":"MGMT unknown/indeterminate","eor_gtr":"Extent of resection (GTR)",
 "low_alps_z":"Low-ALPS score (bilateral)","het_x_lowalps":"Heterogeneity x low-ALPS interaction"}
rows=[]
for k in ["score","age_z","sex_male","mgmt_positive","mgmt_unknown","eor_gtr","low_alps_z"]:
    rows.append({"test":"Schoenfeld PH (p)","covariate":lbl[k],
                 "primary_model_overall":round(po[k],3),"model_365day_window":round(so[k],3),
                 "interaction_model_overall":round(io[k],3),"interaction_model_365day":round(io3[k],3)})
rows.append({"test":"Schoenfeld PH (p)","covariate":lbl["het_x_lowalps"],"primary_model_overall":"",
             "model_365day_window":"","interaction_model_overall":round(io["het_x_lowalps"],3),
             "interaction_model_365day":round(io3["het_x_lowalps"],3)})
rows.append({"test":"Schoenfeld GLOBAL (p)","covariate":"GLOBAL test",
             "primary_model_overall":round(pg,3),"model_365day_window":round(sg,3),
             "interaction_model_overall":round(ig,3),"interaction_model_365day":round(ig3,3)})
rows.append({"test":"Non-linearity LRT (chi2, p)","covariate":"Age at MRI",
             "primary_model_overall":f"chi2={nl['age_z'][0]:.3f}, p={nl['age_z'][1]:.3f}",
             "model_365day_window":"","interaction_model_overall":"","interaction_model_365day":""})
rows.append({"test":"Non-linearity LRT (chi2, p)","covariate":"ASL heterogeneity score",
             "primary_model_overall":f"chi2={nl['score'][0]:.3f}, p={nl['score'][1]:.3f}",
             "model_365day_window":"","interaction_model_overall":"","interaction_model_365day":""})
DST=str(PROJ)+"/radiomics_outputs/study_tables/reviewer_response"
pd.DataFrame(rows).to_csv(f"{DST}/table_S5_PH_nonlinearity_N110.csv",index=False)
print("saved table_S5_PH_nonlinearity_N110.csv")
