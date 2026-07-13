"""TABLE S8 baseline included-vs-excluded (all available vars) + TABLE S9 feature-freq dump."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy import stats

PROJ="/Users/rafaelchristodoulou/NoCloud_Codex/Projects/Glioma_Radiomics_Databases.nosync/2026-05-04/i-want-to-extract-uscf-radiomics"
DATA=f"{PROJ}/radiomics_outputs/study_tables/ucsf_full_study_radiomics_clinical_alps.csv.gz"
TIME="clinical_OS"; EV="clinical_1-dead 0-alive"

cl=["clinical_IDH","clinical_WHO CNS Grade","clinical_EOR","clinical_Age at MRI","clinical_Sex",
    "clinical_MGMT status","clinical_1p/19q",TIME,EV]
d=pd.read_csv(DATA,usecols=["sample_id"]+cl,low_memory=False)
d["g"]=pd.to_numeric(d["clinical_WHO CNS Grade"],errors="coerce"); d["os"]=pd.to_numeric(d[TIME],errors="coerce"); d["ev"]=pd.to_numeric(d[EV],errors="coerce")
d["age"]=pd.to_numeric(d["clinical_Age at MRI"],errors="coerce")
eor=d["clinical_EOR"].astype(str).str.upper()
idh=d["clinical_IDH"].astype(str).str.lower().eq("wildtype")&d["g"].eq(4)
c363=d.loc[idh].copy()
c322=c363.loc[eor.loc[c363.index].isin(["GTR","STR"])].copy()
c322_excl=c363.loc[~eor.loc[c363.index].isin(["GTR","STR"])].copy()   # 41
known=(c322["ev"].eq(1))|(c322["os"]>=365)
c259=c322.loc[known & c322["os"].notna() & c322["ev"].isin([0,1])].copy()
c259_excl=c322.loc[~(known & c322["os"].notna() & c322["ev"].isin([0,1]))].copy()  # 63
print(f"363={len(c363)} | 322={len(c322)} excl41={len(c322_excl)} | 259={len(c259)} excl63={len(c259_excl)}")

def mgmt_counts(sub):
    m=sub["clinical_MGMT status"].astype(str).str.lower()
    return int((m=="negative").sum()),int((m=="positive").sum()),int((~m.isin(["positive","negative"])).sum())
def q(sub,col):
    v=pd.to_numeric(sub[col],errors="coerce").dropna(); return f"{v.median():.0f} [{v.quantile(.25):.0f}-{v.quantile(.75):.0f}]"
def sexc(sub):
    s=sub["clinical_Sex"].astype(str).str.upper(); return int((s=="F").sum()),int((s=="M").sum())

S8ROWS=[]
def compare(inc,exc,label):
    print(f"\n===== S8: {label}  (included n={len(inc)} vs excluded n={len(exc)}) =====")
    ai=pd.to_numeric(inc["age"],errors="coerce").dropna(); ae=pd.to_numeric(exc["age"],errors="coerce").dropna()
    mw=stats.mannwhitneyu(ai,ae,alternative="two-sided").pvalue; tt=stats.ttest_ind(ai,ae,equal_var=False).pvalue
    print(f"  Age median[IQR]: inc {q(inc,'age')} | exc {q(exc,'age')} | MWU p={mw:.3f}, Welch t p={tt:.3f}")
    fi,mi=sexc(inc); fe,me=sexc(exc); fp=stats.fisher_exact([[fi,mi],[fe,me]])[1]
    print(f"  Sex F/M: inc {fi}/{mi} ({100*fi/(fi+mi):.0f}% F) | exc {fe}/{me} ({100*fe/(fe+me):.0f}% F) | Fisher p={fp:.3f}")
    ni,pi,ui=mgmt_counts(inc); ne,pe,ue=mgmt_counts(exc)
    try: chi=stats.chi2_contingency([[ni,pi,ui],[ne,pe,ue]])[1]
    except Exception: chi=float("nan")
    print(f"  MGMT neg/pos/unk: inc {ni}/{pi}/{ui} | exc {ne}/{pe}/{ue} | chi2 p={chi:.3f}")
    ei=inc["clinical_EOR"].astype(str).str.upper(); ee=exc["clinical_EOR"].astype(str).str.upper()
    gi,si,oi=int((ei=="GTR").sum()),int((ei=="STR").sum()),int((~ei.isin(["GTR","STR"])).sum())
    ge,se,oe=int((ee=="GTR").sum()),int((ee=="STR").sum()),int((~ee.isin(["GTR","STR"])).sum())
    try: ep=stats.fisher_exact([[gi,si],[ge,se]])[1] if (gi+si>0 and ge+se>0) else float("nan")
    except Exception: ep=float("nan")
    print(f"  EOR GTR/STR/other: inc {gi}/{si}/{oi} | exc {ge}/{se}/{oe} | Fisher(GTR vs STR) p={ep if ep!=ep else round(ep,3)}")
    print(f"  1p/19q: inc non-null={int(inc['clinical_1p/19q'].notna().sum())}/{len(inc)} — GBM IDHwt, 0 codeletions; non-informative")
    S8ROWS.extend([
      {"step":label,"variable":"Age, median [IQR]","included":q(inc,'age'),"excluded":q(exc,'age'),"p":f"MWU {mw:.3f}; Welch t {tt:.3f}"},
      {"step":label,"variable":"Sex, F/M (n)","included":f"{fi}/{mi}","excluded":f"{fe}/{me}","p":f"Fisher {fp:.3f}"},
      {"step":label,"variable":"MGMT neg/pos/unknown (n)","included":f"{ni}/{pi}/{ui}","excluded":f"{ne}/{pe}/{ue}","p":f"chi2 {chi:.3f}"},
      {"step":label,"variable":"EOR GTR/STR/other (n)","included":f"{gi}/{si}/{oi}","excluded":f"{ge}/{se}/{oe}","p":("exclusion criterion" if ep!=ep else f"Fisher(GTR vs STR) {ep:.3f}")},
      {"step":label,"variable":"1p/19q codeleted (n)","included":"0","excluded":"0","p":"non-informative (all IDH-wt GBM)"},
    ])

compare(c322,c322_excl,"363 -> 322 (GTR/STR exclusion)")
compare(c259,c259_excl,"322 -> 259 (censored-before-365d exclusion)")
DST=f"{PROJ}/radiomics_outputs/study_tables/reviewer_response"
pd.DataFrame(S8ROWS).to_csv(f"{DST}/table_S8_baseline_incl_vs_excl.csv",index=False)
print("saved table_S8_baseline_incl_vs_excl.csv")

# ---- S9 dump ----
print("\n\n########## S9: six_classifier_selected_asl_feature_frequency.csv — cohort N=259 ##########")
fp=f"{PROJ}/radiomics_outputs/study_tables/six_classifier_experiments/six_classifier_selected_asl_feature_frequency.csv"
sf=pd.read_csv(fp)
n259=sf[sf["cohort"].eq("idhwt_grade4_gtr_str_all_asl_12mo")].sort_values("selected_folds",ascending=False)
print(f"cohort=idhwt_grade4_gtr_str_all_asl_12mo, model_block(s)={n259['model_block'].unique().tolist()}, rows={len(n259)} (of 25 folds)")
for _,r in n259.iterrows():
    print(f"  {int(r['selected_folds']):2d}/25 ({r['selected_fraction']:.2f})  {r['feature']}")
n259[["feature","feature_class","feature_name","image_type","selected_folds","selected_fraction"]].to_csv(f"{PROJ}/radiomics_outputs/study_tables/reviewer_response/table_S9_feature_selection_N259.csv",index=False)
print("saved table_S9_feature_selection_N259.csv")
