"""TABLE S4 (N=100 half) — full classifier metrics + deltas, regenerated (scratchpad CSVs were wiped).
Reuses run_classifier_experiment; patient-level bootstrap for AUC/PR/Brier CIs + paired deltas;
BH-FDR across all 48 comparisons (24 saved N=259 raw-p + 24 new N=100 raw-p)."""
import warnings; warnings.filterwarnings("ignore")
import sys, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
PROJ="/Users/rafaelchristodoulou/NoCloud_Codex/Projects/Glioma_Radiomics_Databases.nosync/2026-05-04/i-want-to-extract-uscf-radiomics"
sys.path.insert(0,PROJ)
import run_ucsf_asl_alps_six_classifier_experiments as M
FSL=f"{PROJ}/radiomics_outputs/study_tables/fsl_alps_sensitivity/ucsf_full_study_radiomics_clinical_fsl_alps.csv.gz"
from run_ucsf_asl_alps_survival_experiments import CLINICAL_COLS
TIME="clinical_OS"; EV="clinical_1-dead 0-alive"
LAB={"core_clinical":"core","extended_clinical":"core+vol","core_clinical_asl":"core+ASL","extended_clinical_asl":"core+vol+ASL"}
BLOCKS=list(LAB.keys()); PROB={"logistic_l2","elastic_net_logistic","random_forest","extra_trees"}
rng=np.random.default_rng(20260712)

cols=pd.read_csv(FSL,nrows=0).columns.tolist()
asl_cols=[c for c in cols if c.startswith("asl__") and not c.startswith("asl__original_shape_")]
usec=[c for c in CLINICAL_COLS if c in cols]+asl_cols+["alps","alps_status"]
df=pd.read_csv(FSL,usecols=[c for c in dict.fromkeys(usec) if c in cols],low_memory=False)
df[TIME]=pd.to_numeric(df[TIME],errors="coerce"); df[EV]=pd.to_numeric(df[EV],errors="coerce"); df["clinical_WHO CNS Grade"]=pd.to_numeric(df["clinical_WHO CNS Grade"],errors="coerce")
mask=(df["clinical_IDH"].astype(str).str.lower().eq("wildtype")&df["clinical_WHO CNS Grade"].eq(4)
      &df["clinical_EOR"].isin(["GTR","STR"])&df["alps_status"].eq("success")&pd.to_numeric(df["alps"],errors="coerce").notna())
print("mask N (pre known-12mo):",int(mask.sum()))
folds,preds,_=M.run_classifier_experiment(df,"ALPS_valid_N100",mask,BLOCKS,asl_cols)
# patient-level OOF score = mean over repeats
pl=preds.groupby(["model_block","classifier","sample_id"]).agg(y=("endpoint_12mo_mortality","first"),score=("score","mean")).reset_index()
ncoh=pl[pl.model_block.eq("core_clinical")&pl.classifier.eq("logistic_l2")]
print("N=100 cohort size:",ncoh.shape[0],"| 12-mo deaths:",int(ncoh.y.sum()))

def metrics(y,s):
    return roc_auc_score(y,s), average_precision_score(y,s)
def boot(y,s,prob,nb=2000):
    i0=np.where(y==0)[0]; i1=np.where(y==1)[0]; A=[];P=[];B=[]
    for _ in range(nb):
        bi=np.concatenate([rng.choice(i0,len(i0),True),rng.choice(i1,len(i1),True)])
        yy=y[bi]; ss=s[bi]
        A.append(roc_auc_score(yy,ss)); P.append(average_precision_score(yy,ss))
        if prob: B.append(brier_score_loss(yy,ss))
    ci=lambda a:(np.percentile(a,2.5),np.percentile(a,97.5))
    return ci(A),ci(P),(ci(B) if prob else None)

rows=[]; store={}
for clf in M.CLASSIFIERS:
    for blk in BLOCKS:
        sub=pl[pl.model_block.eq(blk)&pl.classifier.eq(clf)].sort_values("sample_id")
        y=sub.y.to_numpy(int); s=sub.score.to_numpy(float); store[(clf,blk)]=(y,s)
        auc,pr=metrics(y,s); prob=clf in PROB
        brier=brier_score_loss(y,(s-s.min())/(s.max()-s.min())) if False else (brier_score_loss(y,s) if prob else None)
        (al,ah),(pl_,ph),bci=boot(y,s,prob)
        rows.append(dict(cohort="ALPS_valid_N100",classifier=clf,block=LAB[blk],
            AUC=f"{auc:.3f} ({al:.3f}-{ah:.3f})",PR_AUC=f"{pr:.3f} ({pl_:.3f}-{ph:.3f})",
            Brier=(f"{brier:.3f} ({bci[0]:.3f}-{bci[1]:.3f})" if prob else "n/a (decision score)"),n=len(y)))
metrics_df=pd.DataFrame(rows)

# paired-bootstrap deltas (same comparisons as N=259 saved)
CMP=[("core+vol","core"),("core+ASL","core"),("core+vol+ASL","core+vol"),("core+vol+ASL","core+ASL")]
inv={v:k for k,v in LAB.items()}
drows=[]
for clf in M.CLASSIFIERS:
    for comp,base in CMP:
        yc,sc=store[(clf,inv[comp])]; yb,sb=store[(clf,inv[base])]
        d0=roc_auc_score(yc,sc)-roc_auc_score(yb,sb)
        i0=np.where(yc==0)[0]; i1=np.where(yc==1)[0]; ds=[]
        for _ in range(2000):
            bi=np.concatenate([rng.choice(i0,len(i0),True),rng.choice(i1,len(i1),True)])
            ds.append((roc_auc_score(yc[bi],sc[bi])-roc_auc_score(yb[bi],sb[bi])))
        ds=np.array(ds); lo,hi=np.percentile(ds,2.5),np.percentile(ds,97.5)
        p=2*min((ds<=0).mean(),(ds>=0).mean()); p=min(1.0,p)
        drows.append(dict(cohort="ALPS_valid_N100",classifier=clf,comparison=f"{comp} vs {base}",
                          dAUC=round(d0,3),ci=f"[{lo:+.3f},{hi:+.3f}]",p=round(p,3)))
deltas_df=pd.DataFrame(drows)

# BH-FDR across all 48 (saved N=259 raw p + new N=100 raw p)
n259=pd.read_csv(f"{PROJ}/radiomics_outputs/study_tables/reviewer_response/table_2A_primary_N259_block_deltas_fdr.csv")
allp=pd.concat([n259[["cohort","classifier","comparison","p"]],deltas_df[["cohort","classifier","comparison","p"]]],ignore_index=True)
m=len(allp); order=allp["p"].rank(method="first").astype(int)
q=allp["p"]*m/order; q=q[::-1].cummin()[::-1].clip(upper=1.0)  # BH
allp["q_bh_combined48"]=q.values
deltas_df=deltas_df.merge(allp[allp.cohort.eq("ALPS_valid_N100")][["classifier","comparison","q_bh_combined48"]],on=["classifier","comparison"],how="left")
print("\nN=100 min q (combined-48 BH-FDR):",round(deltas_df["q_bh_combined48"].min(),3))

DST=f"{PROJ}/radiomics_outputs/study_tables/reviewer_response"
metrics_df.to_csv(f"{DST}/table_S4_N100_metrics.csv",index=False)
deltas_df.to_csv(f"{DST}/table_S4_N100_block_deltas_fdr.csv",index=False)
print("\n########## S4 N=100 METRICS ##########"); print(metrics_df.to_string(index=False))
print("\n########## S4 N=100 DELTAS+FDR ##########"); print(deltas_df.to_string(index=False))
