"""Finalize S4 (combined, calibrated SVM Brier + footnote), S3 (overall-survival Cox, 4 rows),
S8 (EOR 'By definition' + footnote). Persist all to reviewer_response/.

!! The TABLE S3 section below is NOT LEAKAGE-FREE: the heterogeneity score uses the globally
!! hard-coded FIXED10 set with FULL-COHORT z-scoring, and no tumour-volume covariate. The S4/S8
!! sections are unaffected. For the manuscript's claimed leakage-free out-of-fold score and the
!! primary volume-adjusted Cox models, use oof_leakage_free_survival.py in this directory."""
from pathlib import Path
import os
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy import optimize, stats
PROJ = os.environ.get("UCSF_PROJECT_ROOT", str(Path(__file__).resolve().parents[2]))
DST=f"{PROJ}/radiomics_outputs/study_tables/reviewer_response"
FSL=f"{PROJ}/radiomics_outputs/study_tables/fsl_alps_sensitivity/ucsf_full_study_radiomics_clinical_fsl_alps.csv.gz"
TIME="clinical_OS"; EV="clinical_1-dead 0-alive"
FIXED10=["asl__original_glszm_ZoneEntropy","asl__log-sigma-1-0-mm-3D_glszm_ZoneEntropy",
 "asl__log-sigma-2-0-mm-3D_glszm_ZoneEntropy","asl__log-sigma-3-0-mm-3D_glszm_ZoneEntropy",
 "asl__wavelet-LHL_glszm_ZoneEntropy","asl__wavelet-LLH_glszm_ZoneEntropy",
 "asl__log-sigma-1-0-mm-3D_glszm_GrayLevelNonUniformity","asl__log-sigma-2-0-mm-3D_glszm_GrayLevelNonUniformity",
 "asl__log-sigma-3-0-mm-3D_glszm_GrayLevelNonUniformity","asl__wavelet-LHL_glszm_GrayLevelNonUniformity"]

# ================= TABLE S4 (combined, all Brier present) =================
S4FOOT=("AUC and PR-AUC for linear and RBF SVM classifiers are computed from decision-function scores; "
 "Brier scores for these classifiers required probability calibration (Platt/sigmoid scaling, fit within "
 "training folds only) and may reflect a marginally different score distribution than the "
 "decision-function-based discrimination metrics.")
m259=pd.read_csv(f"{DST}/table_2A_primary_N259_metrics.csv").rename(columns={"_n":"n","_event_rate":"event_rate"})
m100=pd.read_csv(f"{DST}/table_S4_N100_metrics.csv")
if "_n" in m100.columns: m100=m100.rename(columns={"_n":"n"})
cal=pd.read_csv(f"{DST}/table_S4_SVM_calibrated_brier.csv")  # cohort,classifier,block,Brier_calibrated,...
calmap={(r.cohort,r.classifier,r.block):r.Brier_calibrated for _,r in cal.iterrows()}
comb=pd.concat([m259[["cohort","classifier","block","AUC","PR_AUC","Brier","n"]],
                m100[["cohort","classifier","block","AUC","PR_AUC","Brier","n"]]],ignore_index=True)
def fixbrier(r):
    if str(r.Brier).startswith("n/a"):
        return calmap.get((r.cohort,r.classifier,r.block),r.Brier)
    return r.Brier
comb["Brier"]=comb.apply(fixbrier,axis=1)
comb["Brier_source"]=comb.apply(lambda r:"calibrated (Platt/sigmoid)" if r.classifier in ("linear_svm","rbf_svm") else "native predict_proba",axis=1)
assert not comb["Brier"].astype(str).str.startswith("n/a").any(), "still have n/a"
comb.to_csv(f"{DST}/table_S4_metrics_complete.csv",index=False)
with open(f"{DST}/table_S4_metrics_complete.csv","a") as f: f.write(f'# FOOTNOTE: {S4FOOT}\n')
print("S4: table_S4_metrics_complete.csv  rows=",len(comb)," any n/a?",comb["Brier"].astype(str).str.startswith("n/a").any())

# ================= TABLE S3 (overall-survival Cox, N=110) =================
def zt(s):
    v=pd.to_numeric(s,errors="coerce"); med=v.median(); f=v.fillna(med); sd=f.std(ddof=0)
    return f*0 if (not np.isfinite(sd) or sd==0) else (f-f.mean())/sd
def cox(time,event,x):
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
df=pd.read_csv(FSL,usecols=["sample_id","alps_status","alps","clinical_IDH","clinical_WHO CNS Grade","clinical_EOR","clinical_Age at MRI","clinical_Sex","clinical_MGMT status",TIME,EV]+FIXED10,low_memory=False)
for cc in ["clinical_WHO CNS Grade",TIME,EV,"alps"]: df[cc]=pd.to_numeric(df[cc],errors="coerce")
idh=df["clinical_IDH"].astype(str).str.lower().eq("wildtype")&df["clinical_WHO CNS Grade"].eq(4)
av=df["alps_status"].eq("success")&df["alps"].notna(); osv=df[TIME].notna()&df[EV].isin([0,1])
eorU=df["clinical_EOR"].astype(str).str.upper()
c=df.loc[idh&av&osv&eorU.isin(["GTR","STR"])].copy().reset_index(drop=True)
score=pd.Series(pd.DataFrame({f:zt(c[f]) for f in FIXED10}).mean(axis=1),name="score"); low=(-zt(c["alps"])).rename("low_alps_z")
core=pd.DataFrame({"age_z":zt(c["clinical_Age at MRI"]),"sex_male":c["clinical_Sex"].astype(str).str.upper().eq("M").astype(float),
 "mgmt_positive":c["clinical_MGMT status"].astype(str).str.lower().eq("positive").astype(float),
 "mgmt_unknown":(~c["clinical_MGMT status"].astype(str).str.lower().isin(["positive","negative"])).astype(float),
 "eor_gtr":c["clinical_EOR"].astype(str).str.upper().eq("GTR").astype(float)})
t=c[TIME]; e=c[EV]
uni=cox(t,e,score.to_frame()); adj=cox(t,e,pd.concat([core,low,score],axis=1))
inter=cox(t,e,pd.concat([core,low,score],axis=1).assign(het_x_lowalps=score.values*low.values))
def g(r,term): x=r[r.term==term].iloc[0]; return f"{x.hr:.2f} ({x.lo:.2f}-{x.hi:.2f})",round(float(x.p),3)
rows=[]
hr,p=g(uni,"score");   rows.append(dict(row="ASL heterogeneity score — unadjusted (univariate)",HR_95CI=hr,p=p,model="univariate Cox"))
hr,p=g(adj,"score");   rows.append(dict(row="ASL heterogeneity score — adjusted",HR_95CI=hr,p=p,model="core covariates + low-ALPS + score"))
hr,p=g(inter,"low_alps_z"); rows.append(dict(row="Low-ALPS score (bilateral)",HR_95CI=hr,p=p,model="interaction model"))
hr,p=g(inter,"het_x_lowalps"); rows.append(dict(row="Heterogeneity x low-ALPS interaction",HR_95CI=hr,p=p,model="interaction model"))
s3=pd.DataFrame(rows); s3.insert(0,"cohort",f"N=110 overall-survival (secondary); {int((e==1).sum())} deaths")
s3.to_csv(f"{DST}/table_S3_overall_survival_cox_N110.csv",index=False)
print("\nS3: table_S3_overall_survival_cox_N110.csv"); print(s3.to_string(index=False))

# ================= TABLE S8 (EOR 'By definition' + footnote) =================
s8=pd.read_csv(f"{DST}/table_S8_baseline_incl_vs_excl.csv")
m=(s8["step"].str.contains("363 -> 322"))&(s8["variable"].str.startswith("EOR"))
s8.loc[m,"p"]="By definition"
s8.to_csv(f"{DST}/table_S8_baseline_incl_vs_excl.csv",index=False)
S8FOOT=("Extent of resection defines this exclusion step (included = gross-total/subtotal resection; "
 "excluded = biopsy-only); group membership and the variable are identical, so no statistical comparison is applicable.")
with open(f"{DST}/table_S8_baseline_incl_vs_excl.csv","a") as f: f.write(f'# FOOTNOTE (EOR, 363->322): {S8FOOT}\n')
print("\nS8: EOR 363->322 cell set to 'By definition' (+footnote). Updated rows:")
print(s8.loc[m,["step","variable","included","excluded","p"]].to_string(index=False))
