"""Re-render Figure S2 (ASL-only RF permutation importance) from the saved summary CSV,
adding a legend for the existing feature-class color scheme. No re-computation."""
import warnings; warnings.filterwarnings("ignore")
import pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
PROJ="/Users/rafaelchristodoulou/NoCloud_Codex/Projects/Glioma_Radiomics_Databases.nosync/2026-05-04/i-want-to-extract-uscf-radiomics"
SRC=f"{PROJ}/radiomics_outputs/study_tables/manuscript_ready/pfi_explainability/asl_pfi_summary.csv"
OUT=f"{PROJ}/radiomics_outputs/study_tables/reviewer_response/FigureS2_ASL_permutation_importance_RF_N259"
GLSZM="#B23A48"; GLRLM="#3478A8"; OTHER="#2E8B57"
def color(fc): return GLSZM if fc=="glszm" else GLRLM if fc=="glrlm" else OTHER

d=pd.read_csv(SRC)
sub=d[(d.model_block=="asl_only")&(d.classifier=="random_forest")].sort_values("mean_auc_drop",ascending=False).head(15).iloc[::-1].copy()
labels=[f"{r.feature_class.upper()} {r.feature_name}\n{r.image_type}" for r in sub.itertuples(index=False)]
colors=[color(r.feature_class) for r in sub.itertuples(index=False)]
fig,ax=plt.subplots(figsize=(8.6,6.4))
ax.barh(labels,sub["mean_auc_drop"],color=colors)
ax.axvline(0,color="#111827",lw=0.8)
ax.set_xlabel("Mean held-out AUC decrease after permutation")
ax.set_title("ASL radiomics permutation feature importance (ASL only, random forest)")
ax.grid(axis="x",color="#E5E7EB",lw=0.8)
ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
xmax=float(sub["mean_auc_drop"].max())
for i,r in enumerate(sub.itertuples(index=False)):
    ax.text(r.mean_auc_drop+0.001,i,f"sel {100*r.selected_fraction:.0f}%",va="center",fontsize=7.8,color="#374151")
ax.set_xlim(0,xmax*1.20)  # headroom so sel% labels + legend don't collide
handles=[Patch(facecolor=GLSZM,label="GLSZM (gray-level size-zone)"),
         Patch(facecolor=OTHER,label="Other (GLDM, first-order, GLCM)"),
         Patch(facecolor=GLRLM,label="GLRLM (gray-level run-length)")]
ax.legend(handles=handles,title="Radiomic feature class",loc="lower right",fontsize=8.6,title_fontsize=9,
          frameon=True,framealpha=0.95,borderpad=0.7)
fig.tight_layout()
for ext in ["png","svg"]: fig.savefig(f"{OUT}.{ext}",dpi=300,bbox_inches="tight"); print("wrote",f"{OUT}.{ext}")
