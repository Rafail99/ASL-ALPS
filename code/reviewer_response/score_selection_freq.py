"""Per-fold selection frequency for the heterogeneity-score features on N=110 (FSL).
Score family = 26 GLSZM ZoneEntropy / GrayLevelNonUniformity features; the score selects top-10 by
univariate training-Cox |z|. Fixed in-sample set = ASL_HETEROGENEITY_FEATURES (10). Self-contained."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from collections import Counter
from scipy import optimize, stats
from sklearn.model_selection import StratifiedKFold

PROJ="/Users/rafaelchristodoulou/NoCloud_Codex/Projects/Glioma_Radiomics_Databases.nosync/2026-05-04/i-want-to-extract-uscf-radiomics"
FSL=f"{PROJ}/radiomics_outputs/study_tables/fsl_alps_sensitivity/ucsf_full_study_radiomics_clinical_fsl_alps.csv.gz"
TIME="clinical_OS"; EV="clinical_1-dead 0-alive"
FIXED10=["asl__original_glszm_ZoneEntropy","asl__log-sigma-1-0-mm-3D_glszm_ZoneEntropy",
 "asl__log-sigma-2-0-mm-3D_glszm_ZoneEntropy","asl__log-sigma-3-0-mm-3D_glszm_ZoneEntropy",
 "asl__wavelet-LHL_glszm_ZoneEntropy","asl__wavelet-LLH_glszm_ZoneEntropy",
 "asl__log-sigma-1-0-mm-3D_glszm_GrayLevelNonUniformity","asl__log-sigma-2-0-mm-3D_glszm_GrayLevelNonUniformity",
 "asl__log-sigma-3-0-mm-3D_glszm_GrayLevelNonUniformity","asl__wavelet-LHL_glszm_GrayLevelNonUniformity"]

def zparams(s):
    v=pd.to_numeric(s,errors="coerce"); med=v.median(); f=v.fillna(med)
    sd=f.std(ddof=0); sd=sd if (np.isfinite(sd) and sd>0) else 1.0
    return float(f.mean()),float(sd),float(med)
def applyz(s,mu,sd,med): return (pd.to_numeric(s,errors="coerce").fillna(med)-mu)/sd

def cox_absz(time,event,x1):
    frame=pd.concat([pd.to_numeric(time,errors="coerce").rename("t"),pd.to_numeric(event,errors="coerce").rename("e"),x1],axis=1).replace([np.inf,-np.inf],np.nan)
    col=x1.columns[0]; frame[col]=pd.to_numeric(frame[col],errors="coerce").fillna(frame[col].median())
    frame=frame.dropna(subset=["t","e"]); frame=frame[(frame["t"]>0)&frame["e"].isin([0,1])]
    xm=frame[[col]].to_numpy(float); m=xm.mean(0); sd=xm.std(0); sd=np.where(sd>1e-8,sd,1.0); xm=(xm-m)/sd
    t=frame["t"].to_numpy(float); e=frame["e"].to_numpy(int); o=np.argsort(-t); xm=xm[o]; e=e[o]
    def nll(b):
        eta=np.clip(xm@b,-50,50); ex=np.exp(eta); r0=np.cumsum(ex); rx=np.cumsum(ex[:,None]*xm,0)
        em=e==1; ll=eta[em].sum()-np.log(r0[em]).sum(); g=xm[em].sum(0)-(rx[em]/r0[em,None]).sum(0)
        return -ll+0.5e-6*float(b@b), -g+1e-6*b
    r=optimize.minimize(lambda b:nll(b)[0],np.zeros(1),jac=lambda b:nll(b)[1],method="BFGS",options={"maxiter":500,"gtol":1e-6})
    se=np.sqrt(np.diag(np.asarray(r.hess_inv)))[0]
    return abs(r.x[0]/se) if se>0 else 0.0

cols=pd.read_csv(FSL,nrows=0).columns.tolist()
FAM=[c for c in cols if c.startswith("asl__") and (c.endswith("glszm_ZoneEntropy") or c.endswith("glszm_GrayLevelNonUniformity"))]
df=pd.read_csv(FSL,usecols=["sample_id","alps_status","alps","clinical_IDH","clinical_WHO CNS Grade","clinical_EOR",TIME,EV]+FAM,low_memory=False)
df["clinical_WHO CNS Grade"]=pd.to_numeric(df["clinical_WHO CNS Grade"],errors="coerce")
df[TIME]=pd.to_numeric(df[TIME],errors="coerce"); df[EV]=pd.to_numeric(df[EV],errors="coerce"); df["alps"]=pd.to_numeric(df["alps"],errors="coerce")
idh=df["clinical_IDH"].astype(str).str.lower().eq("wildtype")&df["clinical_WHO CNS Grade"].eq(4)
av=df["alps_status"].eq("success")&df["alps"].notna(); osv=df[TIME].notna()&df[EV].isin([0,1])
eor=df["clinical_EOR"].astype(str).str.upper()
c=df.loc[idh&av&osv&eor.isin(["GTR","STR"])].copy().reset_index(drop=True)
print(f"N={len(c)} | family size={len(FAM)} | fixed set size={len(FIXED10)}")

def uni_z(idx,col):
    mu,sd,med=zparams(c.loc[idx,col]); return cox_absz(c.loc[idx,TIME],c.loc[idx,EV],applyz(c.loc[idx,col],mu,sd,med).to_frame(col))

insz={col:uni_z(c.index,col) for col in FAM}
ins_top10=set(sorted(FAM,key=lambda x:insz[x],reverse=True)[:10])
print("in-sample top-10 (univariate |z|, full cohort) == hardcoded FIXED10?", ins_top10==set(FIXED10))
print("  in FIXED10 not in in-sample-top10:", sorted(set(FIXED10)-ins_top10))
print("  in in-sample-top10 not in FIXED10:", sorted(ins_top10-set(FIXED10)))

y=(c[EV].astype(int)>0).astype(int).to_numpy(); cnt=Counter(); nfits=0
for seed in range(20):
    for tr,_ in StratifiedKFold(5,shuffle=True,random_state=seed).split(np.zeros(len(c)),y):
        idx=c.index[tr]; zs={col:uni_z(idx,col) for col in FAM}
        for col in sorted(FAM,key=lambda x:zs[x],reverse=True)[:10]: cnt[col]+=1
        nfits+=1
print(f"fold-fits = {nfits} (5 folds x 20 seeds)")

rows=[]
for col in FAM:
    fam="ZoneEntropy" if col.endswith("ZoneEntropy") else "GrayLevelNonUniformity"
    ft=col.replace("asl__","").rsplit("_glszm_",1)[0]
    filt=("original" if ft=="original" else "LoG-sigma" if ft.startswith("log-sigma") else "wavelet")
    rows.append(dict(feature=col,filter=filt,subband=ft,family=fam,in_fixed10=col in FIXED10,
                     insample_absz=round(insz[col],2),sel_folds=cnt[col],sel_freq=round(cnt[col]/nfits,3),
                     vol_class=("robust" if fam=="ZoneEntropy" else "sensitive")))
out=pd.DataFrame(rows).sort_values(["in_fixed10","sel_folds"],ascending=[False,False])
pd.set_option("display.width",240,"display.max_colwidth",72)
print("\n=== ALL 26 family features (fixed-10 first) ===")
print(out[["feature","filter","family","in_fixed10","insample_absz","sel_folds","sel_freq","vol_class"]].to_string(index=False))
out.to_csv(f"{PROJ}/radiomics_outputs/study_tables/reviewer_response/section_R1-3_score_feature_selection_N110.csv",index=False)
print("\nsaved section_R1-3_score_feature_selection_N110.csv")
