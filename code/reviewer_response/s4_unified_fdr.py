"""Unified BH-FDR across all 48 Table-S4b comparisons (24 N=259 + 24 N=100)."""
import pandas as pd, numpy as np
from scipy.stats import false_discovery_control
DST="/Users/rafaelchristodoulou/NoCloud_Codex/Projects/Glioma_Radiomics_Databases.nosync/2026-05-04/i-want-to-extract-uscf-radiomics/radiomics_outputs/study_tables/reviewer_response"

n259=pd.read_csv(f"{DST}/table_2A_primary_N259_block_deltas_fdr.csv")   # cohort,classifier,comparison,dAUC,ci,p,q_bh
n100=pd.read_csv(f"{DST}/table_S4_N100_block_deltas_fdr.csv")           # cohort,classifier,comparison,dAUC,ci,p,q_bh_combined48
keep=["cohort","classifier","comparison","dAUC","ci","p"]
comb=pd.concat([n259[keep],n100[keep]],ignore_index=True)
assert len(comb)==48, len(comb)
comb["q_bh_unified48"]=np.round(false_discovery_control(comb["p"].to_numpy(float),method="bh"),3)

# write combined + per-cohort (unified q replaces the old separate q)
comb.to_csv(f"{DST}/table_S4_all48_block_deltas_fdr_unified.csv",index=False)
c259=comb[comb.cohort.eq("primary_ASL_N259")].copy(); c259.to_csv(f"{DST}/table_S4_N259_block_deltas_fdr_unified.csv",index=False)
c100=comb[comb.cohort.eq("ALPS_valid_N100")].copy(); c100.to_csv(f"{DST}/table_S4_N100_block_deltas_fdr.csv",index=False)  # overwrite w/ unified

mn=comb["q_bh_unified48"].min()
print(f"UNIFIED 48-comparison BH-FDR | min q = {mn:.3f} | any q<0.05? {(comb['q_bh_unified48']<0.05).any()}")
print(f"raw p range: {comb['p'].min():.3f}-{comb['p'].max():.3f} | smallest raw p row:")
print(comb.loc[comb['p'].idxmin(),["cohort","classifier","comparison","dAUC","p","q_bh_unified48"]].to_dict())
print("\n===== N=259 (unified q) =====")
print(c259[["classifier","comparison","dAUC","ci","p","q_bh_unified48"]].to_string(index=False))
print("\n===== N=100 (unified q) =====")
print(c100[["classifier","comparison","dAUC","ci","p","q_bh_unified48"]].to_string(index=False))
print("\nsaved: table_S4_all48_block_deltas_fdr_unified.csv, table_S4_N259_block_deltas_fdr_unified.csv, table_S4_N100_block_deltas_fdr.csv")
