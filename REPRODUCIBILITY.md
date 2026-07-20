# Reproducibility

## Environment (verified, single consolidated venv)
Python **3.12**. Install the pinned stack, then build PyRadiomics from source (it has no wheel for
Python 3.12 and its PyPI sdist is missing C headers):

```bash
python3.12 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
bash build_pyradiomics.sh "$(which python)"
```

Key pinned versions (full list in `requirements.txt`): numpy **1.26.4** (pinned <2 for PyRadiomics
3.1.0 C-extension compatibility), scipy 1.17.1, pandas 2.3.3, scikit-learn 1.9.0, lifelines 0.30.3,
statsmodels 0.14.6, nibabel 5.4.2, SimpleITK 2.5.4, matplotlib 3.11.0, **PyRadiomics 3.1.0**
(built via `build_pyradiomics.sh`).

This environment was validated end-to-end with a smoke test (`code/reviewer_response/sanity_check.py`):
it fits an N=110 **in-sample, non-volume-adjusted** 365-day Cox HR ≈ **2.05** for the ASL heterogeneity
score and re-extracts a single-patient ASL feature (`asl__original_glszm_ZoneEntropy` = 7.713206)
exactly against the cached feature table. This ~2.05 value is only a numerical check that the
Cox/stat and extraction stack runs — it is **not** the manuscript's primary result. The primary
finding is the volume-adjusted, leakage-free **out-of-fold 365-day HR = 1.39 (95% CI 1.07–1.81,
p = 0.015; N=322)**, reproduced by `code/reviewer_response/oof_n322_full_asl_cohort.py` and reported
in the main text (see Tables S3/S6/S7/S11 for the overall-survival, volume-robust, sensitivity, and
candidate-pool breakdowns). The N=322 analysis is deterministic — re-running the script yields
bit-identical output — and the fully nested 1,209-feature screen gives HR 1.33 (95% CI 1.05–1.69),
confirming the result does not depend on the pre-specified feature family. The earlier
N=110-restricted estimate (HR ≈ 2.14) is retained only in the ALPS-subgroup sensitivity script
`oof_leakage_free_survival.py`.

## Configuration (environment variables — no hard-coded paths)
All scripts resolve data locations from environment variables with sensible defaults (see
`code/config.py`). Nothing is hard-coded to a personal machine.

| Variable | Meaning | Default |
|---|---|---|
| `UCSF_PROJECT_ROOT` | root holding `radiomics_outputs/` (assembled study tables + outputs) | repository root |
| `UCSF_PDGM_ROOT` | UCSF-PDGM v5 imaging root (`UCSF-PDGM-v5/` of `*_nifti/` dirs) | `UCSF-PDGM-v5` |
| `UCSF_PDGM_METADATA` | path to `UCSF-PDGM-metadata_v5.csv` | `UCSF-PDGM-metadata_v5.csv` |
| `UCSF_STUDY_DATA_PATH` | optional: direct path to the assembled study CSV | under `UCSF_PROJECT_ROOT` |

Because `UCSF_PROJECT_ROOT` defaults to the repository root, placing (or symlinking) the
`radiomics_outputs/` tree at the repo root lets the table-level reanalysis run with no configuration;
only the raw-imaging steps additionally need `UCSF_PDGM_ROOT`/`UCSF_PDGM_METADATA`. Example:
```bash
export UCSF_PROJECT_ROOT=/data/asl_alps
export UCSF_PDGM_ROOT=/data/UCSF-PDGM-v5
export UCSF_PDGM_METADATA=/data/UCSF-PDGM-metadata_v5.csv
```

## Data provenance
- Source: **UCSF-PDGM v5** (The Cancer Imaging Archive; de-identified, publicly available under its
  data-use terms). Not redistributed in this repository.
- ASL/DTI/segmentations and the assembled radiomics+clinical feature table
  (`ucsf_full_study_radiomics_clinical_alps.csv.gz` and its FSL-ALPS variant) are regenerated from
  the source imaging via `code/pipeline/` (radiomics extraction, FSL/gbarisano DTI-ALPS, table
  assembly). DTI-ALPS uses a **single FSL-based (gbarisano/FSL) pipeline** throughout (eddy, tensor
  fit, FLIRT registration).
- Radiomics extraction uses the **Vamvouras** extraction module, now **bundled** at
  `code/vendor/pipeline_extract_catalogue__1.py` (BSD-3; see below). DTI-ALPS additionally requires
  the external **gbarisano/alps** + **FSL** tools — not redistributed here.

### Vamvouras extraction module (bundled — no external clone needed)
`code/pipeline/run_ucsf_drive_radiomics.py` and `code/reviewer_response/sanity_check.py` (part B)
import the Vamvouras extraction module `pipeline_extract_catalogue__1.py`. It is now **vendored into
this repository** at `code/vendor/pipeline_extract_catalogue__1.py`, so feature extraction runs
without any external checkout. It is redistributed unmodified (except a provenance header) under its
**BSD 3-Clause** license — see `code/vendor/LICENSE` and `code/vendor/README.md`.

- Upstream: <https://github.com/georgeDV2002/Explainable-Radiomics-with-Probability-Calibration-for-Postoperative-Glioblastoma-Surveillance>
  (`code/pipeline_extract_catalogue__1.py`, pinned commit `f7b8966`).
- Fallback: if the vendored file is removed, both scripts fall back to an external clone at
  `$UCSF_PROJECT_ROOT/Explainable-Radiomics-...-Surveillance/code/`.

The extraction config used at runtime is this repo's `config/radiomics_params.yaml` (the upstream
copy is only a fallback if the shipped one is missing).

## Known not-recoverable gaps (report honestly; do not infer)
These could not be recovered from the codebase and must be sourced externally or stated as gaps:

1. **Original PyRadiomics version** used for the manuscript extraction — the original extraction venv
   was deleted and no lock file pins it. (The re-analyses use PyRadiomics 3.1.0 via
   `build_pyradiomics.sh`; whether that matches the original is unverifiable.)
2. **IBSI compliance** — not formally assessed. PyRadiomics implements IBSI-standardized feature
   definitions, but no conformance test was run; state as "IBSI-standardized definitions, conformance
   not formally tested."
3. **Original pipeline library versions** (Python, scikit-learn, etc.) were not pinned; only the
   consolidated re-analysis environment above is version-controlled.
4. **ASL acquisition parameters** — sequence type (pCASL vs PASL), post-label delay, and whether the
   signal is absolute quantified CBF are not in the pipeline/config; obtain from the UCSF-PDGM data
   descriptor. The analysis used within-tumor z-scored (relative) ASL signal, not absolute CBF.
5. **Registration-QC metric** — only a binary pass/fail gate was logged for DTI-ALPS; no quantitative
   registration-quality metric (e.g., Dice/MI threshold) exists. Per-subject registration-QC example
   images do not exist and would need to be generated de novo if required.

## Extraction parameters
`config/radiomics_params.yaml`: Original + LoG (σ = 0.5, 1.0, 2.0, 3.0 mm) + Wavelet (all 8 subbands);
feature classes shape/firstorder/glcm/glrlm/glszm/gldm/ngtdm; `resampledPixelSpacing [1,1,1]`,
`interpolator sitkBSpline`, `normalize: true`, `normalizeScale 100`, `binWidth 25`. ASL is
additionally z-scored within the tumor mask; N4 bias correction is skipped for ASL. 1,223 ASL
features per case (1,209 non-shape + 14 shape).

## Final tables/figures → producing scripts
Final result tables and figures were produced by `code/reviewer_response/` and `code/pipeline/`:

| Output | Script |
|---|---|
| Table S3 (overall-survival Cox) | `reviewer_response/s3_ci.py`, `reviewer_response/s_finalize.py` |
| Table S4 (12-mo classification, unified FDR) | `reviewer_response/s4_unified_fdr.py`, `s4_n100.py`, `s4_svm_brier.py` |
| Table S5 (proportional-hazards / non-linearity) | `reviewer_response/s5_ph.py` |
| Tables S8/S9 (baseline chars; per-fold feature freq) | `reviewer_response/s8_s9.py` |
| Table S10 (ALPS ML contribution) | `reviewer_response/s10_rerun.py` |
| Table S11 (PFI uncertainty / 95% CI) | `reviewer_response/s11_pfi_uncertainty.py` |
| Figure 1 (CONSORT flow) | `reviewer_response/make_figure1_v3.py` |
| Figures 3 & 4 (time-varying HR; etc.) | `pipeline/make_final_figures_3_4.py` |
| Figure S1 (Kaplan–Meier phenotypes) | `reviewer_response/figS1_km.py` |
| Figure S2 (ASL-only RF permutation importance) | `reviewer_response/figS2_legend.py`, `pipeline/compute_asl_pfi_explainability.py` |

These scripts were run in the consolidated environment above. They resolve their input study-table
locations from `UCSF_PROJECT_ROOT` (see `code/config.py`) — **no absolute paths are hard-coded**;
point that variable at the tree holding `radiomics_outputs/` and they run without editing.
