"""TABLE S11 — uncertainty on ASL-only random-forest permutation feature importance.
Per-feature mean AUC-decrease with SD/SE and 95% CI computed across the 5x5 CV fold-repeats
(the folds in which the feature was selected), from the saved fold-level PFI data. Also re-renders
Figure S2 with 95% CI error bars."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy import stats
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
PROJ="/Users/rafaelchristodoulou/NoCloud_Codex/Projects/Glioma_Radiomics_Databases.nosync/2026-05-04/i-want-to-extract-uscf-radiomics"
PFI=f"{PROJ}/radiomics_outputs/study_tables/manuscript_ready/pfi_explainability"
DST=f"{PROJ}/radiomics_outputs/study_tables/reviewer_response"
fold=pd.read_csv(f"{PFI}/asl_pfi_fold_level.csv")
summ=pd.read_csv(f"{PFI}/asl_pfi_summary.csv")
fold=fold[(fold.model_block=="asl_only")&(fold.classifier=="random_forest")]
summ=summ[(summ.model_block=="asl_only")&(summ.classifier=="random_forest")].copy()
top=summ.sort_values("mean_auc_drop",ascending=False).head(15).reset_index(drop=True)

rows=[]
for r in top.itertuples(index=False):
    vals=fold.loc[fold.feature==r.feature,"auc_drop_mean"].to_numpy(float)
    n=len(vals); mean=float(np.mean(vals)); sd=float(np.std(vals,ddof=1)) if n>=2 else np.nan
    se=sd/np.sqrt(n) if n>=2 else np.nan
    if n>=2:
        h=float(stats.t.ppf(0.975,n-1))*se; lo,hi=mean-h,mean+h
    else:
        h=np.nan; lo=hi=np.nan
    rows.append(dict(feature=r.feature,feature_class=r.feature_class,feature_name=r.feature_name,image_type=r.image_type,
        mean_auc_decrease=round(mean,4),sd=None if n<2 else round(sd,4),se=None if n<2 else round(se,4),
        ci95_low=None if n<2 else round(lo,4),ci95_high=None if n<2 else round(hi,4),
        n_folds=n,selection_frequency_pct=round(100*r.selected_fraction,0),ci_halfwidth=h))
S11=pd.DataFrame(rows)
# sanity: mean matches summary
chk=np.allclose(S11["mean_auc_decrease"],top["mean_auc_drop"].round(4),atol=1e-3)
print("mean matches summary:",chk)
out=S11.drop(columns=["ci_halfwidth"])
out.to_csv(f"{DST}/table_S11_pfi_uncertainty_ASLonly_RF.csv",index=False)
pd.set_option("display.width",240,"display.max_colwidth",44)
print(out.to_string(index=False))

# ---- Figure S2 with 95% CI error bars ----
GLSZM="#B23A48"; GLRLM="#3478A8"; OTHER="#2E8B57"
def color(fc): return GLSZM if fc=="glszm" else GLRLM if fc=="glrlm" else OTHER
sub=top.iloc[::-1].reset_index(drop=True)  # ascending for barh
s11r=S11.set_index("feature")
labels=[f"{r.feature_class.upper()} {r.feature_name}\n{r.image_type}" for r in sub.itertuples(index=False)]
colors=[color(r.feature_class) for r in sub.itertuples(index=False)]
xerr=[ (s11r.loc[r.feature,"ci_halfwidth"] if np.isfinite(s11r.loc[r.feature,"ci_halfwidth"]) else 0.0) for r in sub.itertuples(index=False)]
fig,ax=plt.subplots(figsize=(8.8,6.8))
XMAX=0.08  # cap: one n=2 feature has a huge (df=1) CI that would otherwise dominate the axis
ax.barh(labels,sub["mean_auc_drop"],color=colors,
        xerr=xerr,error_kw=dict(ecolor="#333333",elinewidth=1.0,capsize=2.5,capthick=1.0))
ax.axvline(0,color="#111827",lw=0.8)
ax.set_xlabel("Mean held-out AUC decrease after permutation (bars = 95% CI across CV folds)")
ax.set_title("ASL radiomics permutation feature importance (ASL only, random forest)")
ax.grid(axis="x",color="#E5E7EB",lw=0.8); ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
ax.set_xlim(0,XMAX)
for i,r in enumerate(sub.itertuples(index=False)):
    xpos=min(sub["mean_auc_drop"].iloc[i]+xerr[i]+0.002, XMAX*0.93)
    ax.text(xpos,i,f"sel {100*r.selected_fraction:.0f}%",va="center",fontsize=7.6,color="#374151")
handles=[Patch(facecolor=GLSZM,label="GLSZM (gray-level size-zone)"),
         Patch(facecolor=OTHER,label="Other (GLDM, first-order, GLCM)"),
         Patch(facecolor=GLRLM,label="GLRLM (gray-level run-length)")]
ax.legend(handles=handles,title="Radiomic feature class",loc="lower right",fontsize=8.5,title_fontsize=8.8,framealpha=0.95,borderpad=0.7)
fig.tight_layout(rect=[0,0.05,1,1])
fig.text(0.5,0.015,"Error bars: 95% CI across the CV folds in which each feature was selected. Features selected in a single fold (sel 4%) have no CI; "
         "one feature (sel 8%, n=2) has a 95% CI extending beyond the axis.",ha="center",va="bottom",fontsize=7.6,style="italic",color="#555")
for ext in ["png","svg"]: fig.savefig(f"{DST}/FigureS2_ASL_permutation_importance_RF_N259.{ext}",dpi=300,bbox_inches="tight")
print("\nsaved table_S11_pfi_uncertainty_ASLonly_RF.csv + updated FigureS2 (.png/.svg) with error bars")
