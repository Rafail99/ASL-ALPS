"""TABLE S10 (ALPS contribution in ML models) — re-run on FINAL N=100 FSL classifier cohort.
Replicates analyze_alps_classifier_diagnostics.py but sources the FSL study file."""
import warnings; warnings.filterwarnings("ignore")
import sys, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
PROJ="/Users/rafaelchristodoulou/NoCloud_Codex/Projects/Glioma_Radiomics_Databases.nosync/2026-05-04/i-want-to-extract-uscf-radiomics"
sys.path.insert(0,PROJ)
from run_ucsf_asl_alps_six_classifier_experiments import (HORIZON_DAYS,N_REPEATS,N_SPLITS,build_matrix,classifier_factory,classifier_score,make_fixed_time_endpoint)
from run_ucsf_asl_alps_survival_experiments import CLINICAL_COLS, ID_COL
from analyze_alps_classifier_diagnostics import DIAGNOSTIC_CLASSIFIERS, alps_only_permutation_auc_drop, summarize
FSL=f"{PROJ}/radiomics_outputs/study_tables/fsl_alps_sensitivity/ucsf_full_study_radiomics_clinical_fsl_alps.csv.gz"
DST=f"{PROJ}/radiomics_outputs/study_tables/reviewer_response"

cols=pd.read_csv(FSL,nrows=0).columns.tolist()
asl_cols=[c for c in cols if c.startswith("asl__") and not c.startswith("asl__original_shape_")]
usecols=[c for c in CLINICAL_COLS if c in cols]+asl_cols+["alps","alps_status"]
df=pd.read_csv(FSL,usecols=[c for c in dict.fromkeys(usecols) if c in cols],low_memory=False)
df["clinical_OS"]=pd.to_numeric(df["clinical_OS"],errors="coerce"); df["clinical_1-dead 0-alive"]=pd.to_numeric(df["clinical_1-dead 0-alive"],errors="coerce")
df["clinical_WHO CNS Grade"]=pd.to_numeric(df["clinical_WHO CNS Grade"],errors="coerce"); df["alps"]=pd.to_numeric(df["alps"],errors="coerce")
endpoint,known=make_fixed_time_endpoint(df,HORIZON_DAYS)
mask=(df["clinical_IDH"].astype(str).str.lower().eq("wildtype")&df["clinical_WHO CNS Grade"].eq(4)&df["clinical_EOR"].isin(["GTR","STR"])
      &df["alps_status"].eq("success")&df["alps"].notna())
cohort=df.loc[mask&known].copy(); cohort["endpoint_12mo_mortality"]=endpoint.loc[cohort.index].astype(int)
max_asl=12 if len(cohort)>=180 else 8
print(f"N=100 diagnostic cohort: N={len(cohort)}, 12-mo deaths={int(cohort['endpoint_12mo_mortality'].sum())}")

rows=[]; y_all=cohort["endpoint_12mo_mortality"].to_numpy(int)
for rep in range(N_REPEATS):
    skf=StratifiedKFold(N_SPLITS,shuffle=True,random_state=202605060+rep)
    for fold,(tr,te) in enumerate(skf.split(cohort,y_all),1):
        trd=cohort.iloc[tr].copy(); ted=cohort.iloc[te].copy()
        ytr=trd["endpoint_12mo_mortality"].to_numpy(int); yte=ted["endpoint_12mo_mortality"].to_numpy(int)
        for block in ["core_clinical_alps","core_clinical_asl_alps"]:
            xtr,xte,names,sel=build_matrix(trd,ted,ytr,block,asl_cols,max_asl_features=max_asl)
            aidx=names.index("alps::alps")
            for clf in DIAGNOSTIC_CLASSIFIERS:
                m=classifier_factory(clf,random_state=202605060+rep*10+fold); m.fit(xtr,ytr)
                fa=float(roc_auc_score(yte,classifier_score(m,xte)))
                coef=float(np.ravel(m.coef_)[aidx]) if hasattr(m,"coef_") else np.nan
                pm=ps=rk=np.nan
                if clf in {"random_forest","extra_trees"}:
                    pm,ps=alps_only_permutation_auc_drop(m,xte,yte,aidx,rng=np.random.default_rng(202605060+rep*100+fold),n_repeats=50)
                    if hasattr(m,"feature_importances_"):
                        order=np.argsort(m.feature_importances_)[::-1]; rk=int(np.where(order==aidx)[0][0]+1)
                rows.append(dict(cohort="idhwt_grade4_gtr_str_alps_success_12mo_FSL_N100",model_block=block,classifier=clf,
                    repeat=rep+1,fold=fold,n_train=len(trd),n_test=len(ted),n_features=len(names),
                    alps_coefficient_or_weight=coef,fold_auc=fa,alps_permutation_auc_drop=pm,alps_permutation_rank=rk))
detail=pd.DataFrame(rows); detail.to_csv(f"{DST}/table_S10_alps_contribution_N100_detail.csv",index=False)

srows=[]
for keys,sub in detail.groupby(["model_block","classifier"]):
    cs=summarize(sub["alps_coefficient_or_weight"]); ps=summarize(sub["alps_permutation_auc_drop"])
    srows.append(dict(model_block=keys[0],classifier=keys[1],n_folds=len(sub),mean_fold_auc=round(sub["fold_auc"].mean(),3),
        alps_coef_median=round(cs["median"],3) if cs["median"]==cs["median"] else np.nan,
        alps_coef_negative_fraction=round(cs["negative_fraction"],3) if cs["negative_fraction"]==cs["negative_fraction"] else np.nan,
        alps_coef_positive_fraction=round(cs["positive_fraction"],3) if cs["positive_fraction"]==cs["positive_fraction"] else np.nan,
        alps_perm_auc_drop_median=round(ps["median"],4) if ps["median"]==ps["median"] else np.nan,
        alps_perm_rank_median=round(sub["alps_permutation_rank"].median(),1) if sub["alps_permutation_rank"].notna().any() else np.nan,
        alps_perm_rank_mean=round(sub["alps_permutation_rank"].mean(),1) if sub["alps_permutation_rank"].notna().any() else np.nan))
summary=pd.DataFrame(srows).sort_values(["model_block","classifier"])
summary.to_csv(f"{DST}/table_S10_alps_contribution_N100_summary.csv",index=False)
pd.set_option("display.width",200)
print("\n########## TABLE S10 (N=100) — ALPS contribution summary ##########")
print(summary.to_string(index=False))
print("\nsaved table_S10_alps_contribution_N100_detail.csv + _summary.csv")
