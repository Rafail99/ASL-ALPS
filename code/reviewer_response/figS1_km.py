"""Figure S1 — four-group phenotype Kaplan-Meier on the FINAL N=104 strict-contralateral cohort
(GTR/STR, FSL ALPS). KM curves + at-risk table + censor ticks + legend w/ medians + raw log-rank p."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from lifelines import KaplanMeierFitter
from lifelines.statistics import multivariate_logrank_test
PROJ="/Users/rafaelchristodoulou/NoCloud_Codex/Projects/Glioma_Radiomics_Databases.nosync/2026-05-04/i-want-to-extract-uscf-radiomics"
CONTRA=f"{PROJ}/radiomics_outputs/study_tables/fsl_alps_contralateral/contralateral_alps_patient_scores.csv"
OUT=f"{PROJ}/radiomics_outputs/study_tables/reviewer_response/FigureS1_KM_fourgroup_phenotype_N104"
TIME="clinical_OS"; EV="clinical_1-dead 0-alive"
GROUP_ORDER=["High ASL heterogeneity + low contralateral ALPS","High ASL heterogeneity + high contralateral ALPS",
             "Low ASL heterogeneity + low contralateral ALPS","Low ASL heterogeneity + high contralateral ALPS"]
COL={GROUP_ORDER[0]:"#B23A48",GROUP_ORDER[1]:"#D98E04",GROUP_ORDER[2]:"#3478A8",GROUP_ORDER[3]:"#2E8B57"}

df=pd.read_csv(CONTRA)
for c in ["clinical_WHO CNS Grade",TIME,EV]: df[c]=pd.to_numeric(df[c],errors="coerce")
valid=df["contralateral_alps_valid"].astype(str).str.lower().isin(["true","1"])
eor=df["clinical_EOR"].astype(str).str.upper()
c=df[df["side_rule"].eq("strict80_marginclean") & df["clinical_IDH"].astype(str).str.lower().eq("wildtype")
     & df["clinical_WHO CNS Grade"].eq(4) & valid & eor.isin(["GTR","STR"])].copy()   # <-- GTR/STR => N=104
c=c.dropna(subset=[TIME,EV])
asl_cut=float(c["asl_heterogeneity_z"].median()); alps_cut=float(c["contralateral_alps"].mean())
c["hi_het"]=c["asl_heterogeneity_z"]>=asl_cut; c["lo_alps"]=c["contralateral_alps"]<=alps_cut
c["group"]=np.select([c.hi_het&c.lo_alps, c.hi_het&~c.lo_alps, ~c.hi_het&c.lo_alps], GROUP_ORDER[:3], default=GROUP_ORDER[3])
print(f"N={len(c)} events={int((c[EV]==1).sum())}  asl_cut={asl_cut:.3f} alps_cut={alps_cut:.3f}")
lr=multivariate_logrank_test(c[TIME],c["group"],c[EV]); p=lr.p_value
print(f"log-rank chi2={lr.test_statistic:.3f} p={p:.3f}")
for g in GROUP_ORDER:
    s=c[c.group==g]; km=KaplanMeierFitter().fit(s[TIME],s[EV]); print(f"  {g[:38]:38s} n={len(s):2d} ev={int((s[EV]==1).sum()):2d} median={km.median_survival_time_:.0f}")

# ---- plot ----
from matplotlib.lines import Line2D
SHORT={GROUP_ORDER[0]:"High-het / low-ALPS",GROUP_ORDER[1]:"High-het / high-ALPS",
       GROUP_ORDER[2]:"Low-het / low-ALPS",GROUP_ORDER[3]:"Low-het / high-ALPS"}
fig=plt.figure(figsize=(9.6,8.6)); ax=fig.add_axes([0.20,0.42,0.77,0.50]); xmax=float(max(c[TIME]))*1.02
medians={}
for g in GROUP_ORDER:
    s=c[c.group==g]; k=KaplanMeierFitter().fit(s[TIME],s[EV]); medians[g]=k.median_survival_time_
    k.plot_survival_function(ax=ax,ci_show=False,color=COL[g],lw=2.3,censor_styles={"marker":"|","ms":7},show_censors=True,label="_nolegend_")
ax.set_xlim(0,xmax); ax.set_ylim(0,1.02)
ax.set_xlabel("Time from imaging (days)",fontsize=11); ax.set_ylabel("Overall survival probability",fontsize=11)
ax.set_title("Figure S1. Overall survival by ASL-heterogeneity / contralateral DTI-ALPS phenotype",fontsize=12,fontweight="bold",pad=12)
handles=[Line2D([0],[0],color=COL[g],lw=2.4) for g in GROUP_ORDER]
labels=[f"{SHORT[g]}  (n={len(c[c.group==g])}, median {medians[g]:.0f} d)" for g in GROUP_ORDER]
ax.legend(handles,labels,loc="upper right",fontsize=9,frameon=True,framealpha=0.92)
ax.annotate(f"Log-rank (unadjusted, raw grouping): p = {p:.3f}\n(NS; collapses further after tumor-volume adjustment — see Table S/Section)",
            xy=(0.015,0.03),xycoords="axes fraction",fontsize=8.8,style="italic",color="#333",va="bottom")
ax.grid(alpha=0.25,lw=0.7)
# ---- at-risk table ----
tax=fig.add_axes([0.20,0.14,0.77,0.22]); tax.axis("off")
times=np.arange(0,int(max(c[TIME]))+1,180)
tax.set_xlim(0,xmax); tax.set_ylim(-1.0,len(GROUP_ORDER)+0.6)
tax.text(0,len(GROUP_ORDER)+0.15,"Number at risk",fontsize=10,fontweight="bold")
for i,g in enumerate(GROUP_ORDER):
    row=len(GROUP_ORDER)-1-i; s=c[c.group==g]
    for t0 in times:
        tax.text(t0,row,str(int((pd.to_numeric(s[TIME])>=t0).sum())),ha="center",va="center",fontsize=8.6,color=COL[g])
    tax.text(-xmax*0.015,row,SHORT[g],ha="right",va="center",fontsize=8.4,color=COL[g])
for t0 in times: tax.text(t0,-0.7,str(t0),ha="center",va="center",fontsize=8.6,color="#333")
tax.text(-xmax*0.015,-0.7,"Days",ha="right",va="center",fontsize=8.4,color="#333")
for ext in ["png","svg"]: plt.savefig(f"{OUT}.{ext}",dpi=300,facecolor="white"); print("wrote",f"{OUT}.{ext}")
