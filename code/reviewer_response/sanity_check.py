"""End-to-end environment SMOKE TEST in the consolidated pubenv (not a reproduction of the
headline result):
(A) fit an N=110 in-sample 365-day Cox HR for the ASL heterogeneity score (expected ~2.05-2.06).
    NOTE: this model is NOT volume-adjusted and is fit in-sample; it is only a numerical check that
    the Cox/stat stack runs, and is DISTINCT from the manuscript's primary finding
    (volume-adjusted, leakage-free out-of-fold 365-day HR 2.14, 95% CI 1.23-3.71).
(B) re-extract one patient's ASL glszm ZoneEntropy and match the cached study-CSV value.
Exercises pandas/numpy/scipy (Cox) and SimpleITK/nibabel/pyradiomics (extraction) in ONE env."""
import os
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, importlib.util
from pathlib import Path
from scipy import optimize, stats

PROJ = Path(os.environ.get("UCSF_PROJECT_ROOT", str(Path(__file__).resolve().parents[2])))
FSL=PROJ/"radiomics_outputs/study_tables/fsl_alps_sensitivity/ucsf_full_study_radiomics_clinical_fsl_alps.csv.gz"
REPO=PROJ/"Explainable-Radiomics-with-Probability-Calibration-for-Postoperative-Glioblastoma-Surveillance"/"code"
# Prefer this repo's own extraction config; fall back to the external Vamvouras repo's copy.
_SHIPPED_PARAMS=Path(__file__).resolve().parents[2]/"config"/"radiomics_params.yaml"
PARAMS=_SHIPPED_PARAMS if _SHIPPED_PARAMS.is_file() else REPO/"radiomics_params.yaml"
DRIVE = Path(os.environ.get("UCSF_PDGM_ROOT", "UCSF-PDGM-v5"))
TIME="clinical_OS"; EV="clinical_1-dead 0-alive"
FIXED10=["asl__original_glszm_ZoneEntropy","asl__log-sigma-1-0-mm-3D_glszm_ZoneEntropy",
 "asl__log-sigma-2-0-mm-3D_glszm_ZoneEntropy","asl__log-sigma-3-0-mm-3D_glszm_ZoneEntropy",
 "asl__wavelet-LHL_glszm_ZoneEntropy","asl__wavelet-LLH_glszm_ZoneEntropy",
 "asl__log-sigma-1-0-mm-3D_glszm_GrayLevelNonUniformity","asl__log-sigma-2-0-mm-3D_glszm_GrayLevelNonUniformity",
 "asl__log-sigma-3-0-mm-3D_glszm_GrayLevelNonUniformity","asl__wavelet-LHL_glszm_GrayLevelNonUniformity"]

def zt(s):
    v=pd.to_numeric(s,errors="coerce"); med=v.median(); f=v.fillna(med); sd=f.std(ddof=0)
    return f*0 if (not np.isfinite(sd) or sd==0) else (f-f.mean())/sd
def meanz(df,feats): return pd.DataFrame({f:zt(df[f]) for f in feats if f in df.columns}).mean(axis=1)

def cox_fit(time,event,x,ridge=1e-6):
    fr=pd.concat([pd.to_numeric(time,errors="coerce").rename("t"),pd.to_numeric(event,errors="coerce").rename("e"),x],axis=1).replace([np.inf,-np.inf],np.nan)
    for c in x.columns: fr[c]=pd.to_numeric(fr[c],errors="coerce").fillna(fr[c].median())
    fr=fr.dropna(subset=["t","e"]); fr=fr[(fr["t"]>0)&fr["e"].isin([0,1])]
    nm=list(x.columns); xm=fr[nm].to_numpy(float); mu=xm.mean(0); sd=xm.std(0); sd=np.where(sd>1e-8,sd,1.0); xm=(xm-mu)/sd
    t=fr["t"].to_numpy(float); e=fr["e"].to_numpy(int); o=np.argsort(-t); xm=xm[o]; e=e[o]
    def nll(b):
        eta=np.clip(xm@b,-50,50); ex=np.exp(eta); r0=np.cumsum(ex); rx=np.cumsum(ex[:,None]*xm,0)
        em=e==1; ll=eta[em].sum()-np.log(r0[em]).sum(); g=xm[em].sum(0)-(rx[em]/r0[em,None]).sum(0)
        return -ll+0.5*ridge*float(b@b), -g+ridge*b
    r=optimize.minimize(lambda b:nll(b)[0],np.zeros(len(nm)),jac=lambda b:nll(b)[1],method="BFGS",options={"maxiter":500,"gtol":1e-6})
    se=np.sqrt(np.diag(np.asarray(r.hess_inv)))
    return pd.DataFrame({"term":nm,"hr":np.exp(r.x),"lo":np.exp(r.x-1.96*se),"hi":np.exp(r.x+1.96*se),"p":2*stats.norm.sf(np.abs(r.x/se))})

# ----- (A) Cox HR -----
cols=pd.read_csv(FSL,nrows=0).columns.tolist()
use=["sample_id","alps_status","alps","clinical_IDH","clinical_WHO CNS Grade","clinical_EOR","clinical_Age at MRI","clinical_Sex","clinical_MGMT status",TIME,EV]+FIXED10
df=pd.read_csv(FSL,usecols=use,low_memory=False)
for c in ["clinical_WHO CNS Grade",TIME,EV,"alps"]: df[c]=pd.to_numeric(df[c],errors="coerce")
idh=df["clinical_IDH"].astype(str).str.lower().eq("wildtype")&df["clinical_WHO CNS Grade"].eq(4)
av=df["alps_status"].eq("success")&df["alps"].notna(); osv=df[TIME].notna()&df[EV].isin([0,1])
eor=df["clinical_EOR"].astype(str).str.upper()
c=df.loc[idh&av&osv&eor.isin(["GTR","STR"])].copy().reset_index(drop=True)
core=pd.DataFrame({"age_z":zt(c["clinical_Age at MRI"]),
  "sex_male":c["clinical_Sex"].astype(str).str.upper().eq("M").astype(float),
  "mgmt_positive":c["clinical_MGMT status"].astype(str).str.lower().eq("positive").astype(float),
  "mgmt_unk":(~c["clinical_MGMT status"].astype(str).str.lower().isin(["positive","negative"])).astype(float),
  "eor_gtr":c["clinical_EOR"].astype(str).str.upper().eq("GTR").astype(float)})
low_alps_z=-zt(c["alps"]); score=meanz(c,FIXED10).rename("score")
t=c[TIME]; e=c[EV]; t365=np.minimum(t,365); e365=((e==1)&(t<365)).astype(int)
design=pd.concat([core,low_alps_z.rename("low_alps_z"),score],axis=1)
r=cox_fit(t365,e365,design); row=r[r["term"]=="score"].iloc[0]
print(f"(A) N={len(c)} in-sample 365-day score HR = {row['hr']:.2f} ({row['lo']:.2f}-{row['hi']:.2f}) p={row['p']:.4f}")
print(f"    expected ~2.05-2.06  -> {'PASS' if 2.00<=row['hr']<=2.10 else 'CHECK'}")

# ----- (B) single-patient pyradiomics extraction -----
import SimpleITK as sitk
# Prefer the vendored extraction module (code/vendor/); fall back to an external clone under PROJ.
_VENDORED=Path(__file__).resolve().parents[1]/"vendor"/"pipeline_extract_catalogue__1.py"
_MODULE=_VENDORED if _VENDORED.is_file() else REPO/"pipeline_extract_catalogue__1.py"
spec=importlib.util.spec_from_file_location("vp",_MODULE)
vp=importlib.util.module_from_spec(spec); spec.loader.exec_module(vp); vp.UCSF_MODALITIES={"ASL":"asl"}
sid=next((s for s in c["sample_id"] if (DRIVE/f"{s}_nifti"/f"{s}_tumor_segmentation.nii.gz").exists()
          and (DRIVE/f"{s}_nifti"/f"{s}_ASL.nii.gz").exists()), None)
if sid is None:
    print("(B) SKIPPED: no cohort ASL+mask materialized on Drive right now (extraction path not testable offline)")
else:
    d=DRIVE/f"{sid}_nifti"
    mask=vp.to_sitk(vp.load_nifti(d/f"{sid}_tumor_segmentation.nii.gz"))
    mres=mask if vp.is_isotropic_1mm(mask) else vp.resample_isotropic(mask,spacing=vp.TARGET_SPACING,is_label=True)
    mbin=sitk.Cast(mres>0,sitk.sitkUInt8)
    img=vp.resample_to_ref(vp.to_sitk(vp.load_nifti(d/f"{sid}_ASL.nii.gz")),ref=mres,is_label=False)
    if vp.ZSCORE_WITHIN_MASK: img=vp.zscore_within_mask(img,mbin)
    feats=vp.extract_features({"ASL":img},PARAMS,"UCSF",sid,sid,mbin)
    k="asl__original_glszm_ZoneEntropy"
    rec=float(feats[k]); cac=float(pd.read_csv(FSL,usecols=["sample_id",k]).query("sample_id==@sid")[k].iloc[0])
    print(f"(B) patient {sid}: recomputed {k}={rec:.6f} vs cached {cac:.6f} -> {'PASS' if abs(rec-cac)<=1e-3*max(1,abs(cac)) else 'DIFF'}")
