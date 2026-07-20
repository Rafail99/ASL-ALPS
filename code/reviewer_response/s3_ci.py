"""TABLE S3 — exact HR (95% CI) for low-ALPS score and heterogeneity x low-ALPS interaction,
N=110 overall-survival model (and 365-day, for correct labeling).

!! NOT LEAKAGE-FREE — the heterogeneity score below is built from a globally hard-coded 10-feature
!! set (FIXED10) that was chosen on the full cohort, and each feature is z-scored using FULL-COHORT
!! means/SDs. Held-out information therefore enters the score. This script is retained only because
!! the low-ALPS and interaction terms it reports are unaffected in substance.
!! For the manuscript's claimed leakage-free out-of-fold heterogeneity score and the primary
!! volume-adjusted survival models, use oof_leakage_free_survival.py in this directory."""
from pathlib import Path
import os
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy import optimize, stats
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
def cox_fit(time,event,x):
    fr=pd.concat([pd.to_numeric(time,errors="coerce").rename("t"),pd.to_numeric(event,errors="coerce").rename("e"),x],axis=1).replace([np.inf,-np.inf],np.nan)
    for c in x.columns: fr[c]=pd.to_numeric(fr[c],errors="coerce").fillna(fr[c].median())
    fr=fr.dropna(subset=["t","e"]); fr=fr[(fr["t"]>0)&fr["e"].isin([0,1])]
    nm=list(x.columns); xm=fr[nm].to_numpy(float); mu=xm.mean(0); sd=xm.std(0); sd=np.where(sd>1e-8,sd,1.0); xm=(xm-mu)/sd
    t=fr["t"].to_numpy(float); e=fr["e"].to_numpy(int); o=np.argsort(-t); xm=xm[o]; e=e[o]
    def nll(b):
        eta=np.clip(xm@b,-50,50); ex=np.exp(eta); r0=np.cumsum(ex); rx=np.cumsum(ex[:,None]*xm,0)
        em=e==1; ll=eta[em].sum()-np.log(r0[em]).sum(); g=xm[em].sum(0)-(rx[em]/r0[em,None]).sum(0)
        return -ll+0.5e-6*float(b@b), -g+1e-6*b
    r=optimize.minimize(lambda b:nll(b)[0],np.zeros(len(nm)),jac=lambda b:nll(b)[1],method="BFGS",options={"maxiter":500,"gtol":1e-6})
    se=np.sqrt(np.diag(np.asarray(r.hess_inv)))
    return pd.DataFrame({"term":nm,"hr":np.exp(r.x),"lo":np.exp(r.x-1.96*se),"hi":np.exp(r.x+1.96*se),"p":2*stats.norm.sf(np.abs(r.x/se))})
cols=pd.read_csv(FSL,nrows=0).columns.tolist()
use=["sample_id","alps_status","alps","clinical_IDH","clinical_WHO CNS Grade","clinical_EOR","clinical_Age at MRI","clinical_Sex","clinical_MGMT status",TIME,EV]+FIXED10
df=pd.read_csv(FSL,usecols=use,low_memory=False)
for cc in ["clinical_WHO CNS Grade",TIME,EV,"alps"]: df[cc]=pd.to_numeric(df[cc],errors="coerce")
idh=df["clinical_IDH"].astype(str).str.lower().eq("wildtype")&df["clinical_WHO CNS Grade"].eq(4)
av=df["alps_status"].eq("success")&df["alps"].notna(); osv=df[TIME].notna()&df[EV].isin([0,1])
eor=df["clinical_EOR"].astype(str).str.upper()
c=df.loc[idh&av&osv&eor.isin(["GTR","STR"])].copy().reset_index(drop=True)
score=pd.Series(pd.DataFrame({f:zt(c[f]) for f in FIXED10}).mean(axis=1),name="score")
low=(-zt(c["alps"])).rename("low_alps_z")
X=pd.DataFrame({"score":score,"age_z":zt(c["clinical_Age at MRI"]),
  "sex_male":c["clinical_Sex"].astype(str).str.upper().eq("M").astype(float),
  "mgmt_positive":c["clinical_MGMT status"].astype(str).str.lower().eq("positive").astype(float),
  "mgmt_unknown":(~c["clinical_MGMT status"].astype(str).str.lower().isin(["positive","negative"])).astype(float),
  "eor_gtr":c["clinical_EOR"].astype(str).str.upper().eq("GTR").astype(float),"low_alps_z":low})
Xi=X.assign(het_x_lowalps=score.values*low.values)
t=c[TIME]; e=c[EV]; t365=np.minimum(t,365); e365=((e==1)&(t<365)).astype(int)
def show(r,label):
    print(f"\n{label}")
    for term in ["low_alps_z","het_x_lowalps"]:
        row=r[r["term"].eq(term)]
        if len(row): x=row.iloc[0]; print(f"   {term:14s} HR {x['hr']:.2f} ({x['lo']:.2f}-{x['hi']:.2f}) p={x['p']:.3f}")
print(f"N={len(c)} overall events={int((e==1).sum())}")
show(cox_fit(t,e,Xi),"OVERALL-survival interaction model (N=110):")
show(cox_fit(t365,e365,Xi),"365-day interaction model (N=110):")
