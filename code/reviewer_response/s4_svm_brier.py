"""TABLE S4 — Brier scores for linear_svm & rbf_svm via Platt (sigmoid) calibration, leakage-free
(CalibratedClassifierCV fit on train folds only), both cohorts, 4 blocks. Also recompute calibrated
AUC/PR to confirm vs the decision-score versions."""
import warnings; warnings.filterwarnings("ignore")
import sys, numpy as np, pandas as pd
from collections import defaultdict
from sklearn.model_selection import StratifiedKFold
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
PROJ="/Users/rafaelchristodoulou/NoCloud_Codex/Projects/Glioma_Radiomics_Databases.nosync/2026-05-04/i-want-to-extract-uscf-radiomics"
sys.path.insert(0,PROJ)
import run_ucsf_asl_alps_six_classifier_experiments as M
from run_ucsf_asl_alps_survival_experiments import CLINICAL_COLS, ID_COL
PY=f"{PROJ}/radiomics_outputs/study_tables/ucsf_full_study_radiomics_clinical_alps.csv.gz"
FSL=f"{PROJ}/radiomics_outputs/study_tables/fsl_alps_sensitivity/ucsf_full_study_radiomics_clinical_fsl_alps.csv.gz"
TIME="clinical_OS"; EV="clinical_1-dead 0-alive"
LAB={"core_clinical":"core","extended_clinical":"core+vol","core_clinical_asl":"core+ASL","extended_clinical_asl":"core+vol+ASL"}
BLOCKS=list(LAB); SVMS=["linear_svm","rbf_svm"]
rng=np.random.default_rng(20260712)

def load(path, alps_req):
    cols=pd.read_csv(path,nrows=0).columns.tolist()
    asl=[c for c in cols if c.startswith("asl__") and not c.startswith("asl__original_shape_")]
    uc=[c for c in CLINICAL_COLS if c in cols]+asl+(["alps","alps_status"] if alps_req else [])
    df=pd.read_csv(path,usecols=[c for c in dict.fromkeys(uc) if c in cols],low_memory=False)
    df[TIME]=pd.to_numeric(df[TIME],errors="coerce"); df[EV]=pd.to_numeric(df[EV],errors="coerce")
    df["clinical_WHO CNS Grade"]=pd.to_numeric(df["clinical_WHO CNS Grade"],errors="coerce")
    m=(df["clinical_IDH"].astype(str).str.lower().eq("wildtype")&df["clinical_WHO CNS Grade"].eq(4)&df["clinical_EOR"].isin(["GTR","STR"]))
    if alps_req: m=m&df["alps_status"].eq("success")&pd.to_numeric(df["alps"],errors="coerce").notna()
    return df,m,asl

def run_cohort(path, alps_req, cname):
    df,mask,asl=load(path,alps_req)
    endpoint,known=M.make_fixed_time_endpoint(df,M.HORIZON_DAYS)
    cohort=df.loc[mask&known].copy(); cohort["y"]=endpoint.loc[cohort.index].astype(int)
    max_asl=12 if len(cohort)>=180 else 8
    y=cohort["y"].to_numpy(int)
    oof=defaultdict(lambda: defaultdict(list))  # (clf,block) -> sample_id -> [probs]
    truth={}
    for rep in range(M.N_REPEATS):
        skf=StratifiedKFold(M.N_SPLITS,shuffle=True,random_state=202605060+rep)
        for fold,(tr,te) in enumerate(skf.split(cohort,y),1):
            trd=cohort.iloc[tr]; ted=cohort.iloc[te]; ytr=trd["y"].to_numpy(int)
            for blk in BLOCKS:
                xtr,xte,_,_=M.build_matrix(trd,ted,ytr,blk,asl,max_asl_features=max_asl)
                for clf in SVMS:
                    base=M.classifier_factory(clf,random_state=202605060+rep*10+fold)
                    cal=CalibratedClassifierCV(base,method="sigmoid",cv=5)
                    cal.fit(xtr,ytr); pr=cal.predict_proba(xte)[:,1]
                    for sid,tv,pv in zip(ted[ID_COL],ted["y"],pr):
                        oof[(clf,blk)][sid].append(pv); truth[sid]=int(tv)
        print(f"  {cname} repeat {rep+1}/{M.N_REPEATS} done",flush=True)
    rows=[]
    for clf in SVMS:
        for blk in BLOCKS:
            d=oof[(clf,blk)]; sids=sorted(d)
            s=np.array([np.mean(d[i]) for i in sids]); yy=np.array([truth[i] for i in sids])
            brier=brier_score_loss(yy,s); auc=roc_auc_score(yy,s); pr=average_precision_score(yy,s)
            i0=np.where(yy==0)[0]; i1=np.where(yy==1)[0]; B=[];A=[];P=[]
            for _ in range(2000):
                bi=np.concatenate([rng.choice(i0,len(i0),True),rng.choice(i1,len(i1),True)])
                B.append(brier_score_loss(yy[bi],s[bi])); A.append(roc_auc_score(yy[bi],s[bi])); P.append(average_precision_score(yy[bi],s[bi]))
            ci=lambda a:(np.percentile(a,2.5),np.percentile(a,97.5))
            bl,bh=ci(B)
            rows.append(dict(cohort=cname,classifier=clf,block=LAB[blk],
                Brier_calibrated=f"{brier:.3f} ({bl:.3f}-{bh:.3f})",
                AUC_calibrated=f"{auc:.3f}",PR_AUC_calibrated=f"{pr:.3f}"))
    return pd.DataFrame(rows)

r259=run_cohort(PY,False,"primary_ASL_N259")
r100=run_cohort(FSL,True,"ALPS_valid_N100")
out=pd.concat([r259,r100],ignore_index=True)
# compare calibrated AUC/PR to saved decision-score AUC/PR
sav259=pd.read_csv(f"{PROJ}/radiomics_outputs/study_tables/reviewer_response/table_2A_primary_N259_metrics.csv")
sav100=pd.read_csv(f"{PROJ}/radiomics_outputs/study_tables/reviewer_response/table_S4_N100_metrics.csv")
sav=pd.concat([sav259.assign(coh="primary_ASL_N259"),sav100.assign(coh="ALPS_valid_N100")])
def savauc(coh,clf,blk):
    row=sav[(sav.coh==coh)&(sav.classifier==clf)&(sav.block==blk)]
    return (row["AUC"].iloc[0].split(" ")[0], row["PR_AUC"].iloc[0].split(" ")[0]) if len(row) else ("?","?")
out[["AUC_saved_decision","PR_saved_decision"]]=out.apply(lambda r:pd.Series(savauc(r.cohort,r.classifier,r.block)),axis=1)
DST=f"{PROJ}/radiomics_outputs/study_tables/reviewer_response"
out.to_csv(f"{DST}/table_S4_SVM_calibrated_brier.csv",index=False)
print("\n########## SVM CALIBRATED BRIER + AUC/PR CHECK ##########")
print(out.to_string(index=False))
print("\nsaved table_S4_SVM_calibrated_brier.csv")
