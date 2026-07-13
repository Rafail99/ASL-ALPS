"""Figure 1 cohort flow (FSL-consolidated) — reconstructed generator + two added exclusion labels:
  322->259 : '-63 censored <365 d'  ;  259->100 : '-159 not ALPS-valid'. Everything else preserved."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
OUT="/Users/rafaelchristodoulou/NoCloud_Codex/Projects/Glioma_Radiomics_Databases.nosync/2026-05-04/i-want-to-extract-uscf-radiomics/radiomics_outputs/study_tables/reviewer_response/Figure1_cohort_flow.png"
PY="#2E5A88"; PYf="#EAF1F8"; NEU="#333333"; NEUf="#F2F2F2"; EXC="#8A8A8A"
fig,ax=plt.subplots(figsize=(13.6,10.8)); ax.set_xlim(0,100); ax.set_ylim(0,100); ax.axis("off")
def box(x,y,w,h,text,ec,fc,fs=10.5,bold=True):
    ax.add_patch(FancyBboxPatch((x-w/2,y-h/2),w,h,boxstyle="round,pad=0.6,rounding_size=1.4",lw=1.7,edgecolor=ec,facecolor=fc))
    ax.text(x,y,text,ha="center",va="center",fontsize=fs,color="#111",fontweight="bold" if bold else "normal",linespacing=1.35)
def arrow(x1,y1,x2,y2,color=NEU,ls="-",lw=1.8):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle="-|>",mutation_scale=17,lw=lw,color=color,linestyle=ls,shrinkA=1,shrinkB=1))
def excl(x,y,text,w=40,fs=8.6):
    ax.add_patch(FancyBboxPatch((x-w/2,y-3.6),w,7.2,boxstyle="round,pad=0.3,rounding_size=1.0",lw=1.0,edgecolor=EXC,facecolor="white",linestyle=(0,(4,2))))
    ax.text(x,y,text,ha="center",va="center",fontsize=fs,color="#444",style="italic",linespacing=1.25)
def lab(x,y,text,color=EXC,fs=8.0,bold=False):
    ax.text(x,y,text,ha="center",va="center",fontsize=fs,color=color,style="italic" if not bold else "normal",fontweight="bold" if bold else "normal")

# spine
box(27,94,30,6,"490 screened UCSF-PDGM",NEU,NEUf,11)
arrow(27,91,27,88.5)
box(27,84.5,34,6.5,"363 IDH-wildtype WHO grade 4",NEU,NEUf,11)
arrow(27,81.2,27,78.7)
box(27,74.5,40,7,"322 GTR/STR resection\n(shared analytic base)",NEU,NEUf,11)
excl(70,87,"excluded 127: not IDH-wildtype WHO grade 4",w=44)
excl(70,77.5,"excluded 41: not GTR/STR resection",w=44)

# fan-out (all one FSL pipeline -> solid blue)
arrow(27,70.8,18,62.5,PY); arrow(27,70.8,50,62.5,PY); arrow(27,70.8,82,62.5,PY)
box(18,58,30,8.5,"259 known 12-mo status\n(primary ASL classifier)",PY,PYf,9.6)
box(50,58,31,8.5,"110 ALPS-valid SURVIVAL\ncohort  [PRIMARY]",PY,PYf,9.8)
box(82,58,31,9,"104 strict-contralateral\nphenotype  (Fig 3 / Suppl.)",PY,PYf,9.6)
# NEW label on 322->259 arrow
lab(11.5,66.0,"−63 censored <365 d",color="#444",fs=8.0)

# survival 322->110 exclusion
lab(50,53.0,"322 → 110",color=PY,fs=8.2,bold=True); arrow(50,53.7,50,50.2,EXC)
excl(50,46.2,"−212 tumor within ALPS ROI / 5mm margin\n(163 direct, 49 margin);  −0 DTI unavail;  −0 fail",w=41)
# contralateral 110->104 exclusion
lab(82,53.0,"110 → 104",color=PY,fs=8.2,bold=True); arrow(82,53.7,82,50.2,EXC)
excl(82,46.2,"−6 bilateral/midline (laterality <80%);\n−0 contralateral ROI / 5mm overlap",w=41)
# classifier 259->100 with NEW '-159 not ALPS-valid' label
arrow(18,53.7,18,48.3,EXC); lab(18,51.0,"−159 not ALPS-valid",color="#444",fs=8.0)
box(18,43.5,30,8.5,"100 ALPS-valid classifier\n(= 110 ∩ known 12-mo)",PY,PYf,9.6)

# pipeline note
ax.add_patch(FancyBboxPatch((10,22),80,10,boxstyle="round,pad=0.5,rounding_size=1.4",lw=1.5,edgecolor=PY,facecolor=PYf))
ax.text(50,27,"Single DTI-ALPS pipeline throughout: FSL-based (gbarisano/FSL — eddy, dtifit, FLIRT registration; ref 19).\n"
        "All cohorts (110 survival · 100 classifier · 104 contralateral) derive from the same FSL ALPS values and nest cleanly: 322 → 110 → 104.",
        ha="center",va="center",fontsize=10,color="#111",linespacing=1.4)
ax.text(50,12,"Figure 1. Cohort flow. IDH-wildtype WHO grade-4 glioblastoma; GTR/STR resection. DTI-ALPS computed with a single FSL-based pipeline;\n"
        "the strict-contralateral phenotype cohort (N=104) is a nested subset of the primary survival cohort (N=110).",
        ha="center",va="center",fontsize=9,color="#333",linespacing=1.4)
plt.savefig(OUT,dpi=200,bbox_inches="tight",facecolor="white"); print("wrote",OUT)
