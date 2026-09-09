# ASL radiomic heterogeneity & DTI-ALPS in IDH-wildtype glioblastoma (UCSF-PDGM)



## Primary finding
- Higher ASL perfusion heterogeneity is associated with **early (365-day) mortality**, independent of tumor volume and clinical covariates.
- Volume-adjusted, leakage-free out-of-fold **365-day HR = 1.39** (95% CI 1.07–1.81, p = 0.015; N = 322).
- **Time-restricted:** proportional hazards hold within 365 days (Schoenfeld p = 0.73) but not over full follow-up (p = 0.007); time-varying HR **1.37 → 1.14 → 0.66** across 0–180 / 180–365 / 365+ days.
- **Not an artifact of feature selection:** a fully nested screen of all 1,209 non-shape ASL features (candidate pool chosen inside each fold) gives HR **1.33** (1.05–1.69).
- Secondary results are null or volume-confounded: overall survival does not survive volume adjustment (HR 1.17, p = 0.20); 12-month ML classification adds nothing over a volume-aware baseline (min q = 0.43); DTI-ALPS contributes no stable signal.

## Cohorts (single FSL DTI-ALPS pipeline; cleanly nested)
- 490 screened → 363 IDH-wildtype WHO grade 4 → **322 GTR/STR** (primary ASL survival cohort).
- 322 → **259** known 12-month status (ASL classifier) → **100** ALPS-valid classifier.
- 322 → **110** ALPS-valid survival subset (secondary DTI-ALPS only) → **104** strict-contralateral.

## Key scripts 
- `oof_n322_full_asl_cohort.py` — **primary** N=322 survival analysis (pre-specified family + fully nested screen, PH, time-varying HRs).
- `oof_n322_supplementary.py` — Table S6, non-linearity LRT, Table S8 baselines.
- `oof_table_S7_corrected.py` — Table S7 resolution/normalization sensitivity.
- `figures_n322.py` — Figures 2–3.
- `r2_volume_independence.py` — volume-independence analysis (flexible/spline volume models, within-stratum stability, score–volume orthogonalization, negative-control calibration, IPCW).
- `r2_verify_patch.py` — verification of the above (ALPS-subset ρ, penalizer/conditioning check on the raw-volume spline, bootstrap IPCW CI).
- `oof_leakage_free_survival.py` — N=110 ALPS-subgroup sensitivity (superseded as primary).

## Data & reproduction
- Derives from **UCSF-PDGM v5** (via TCIA); raw imaging and feature tables are **not** redistributed — regenerate with `code/pipeline/`.
- Environment, versions, and steps: see **REPRODUCIBILITY.md**.
- License: **MIT**.
