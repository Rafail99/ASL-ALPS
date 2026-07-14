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

This environment was validated end-to-end: it reproduces the primary N=110 in-sample 365-day Cox
HR = **2.05 (1.44–2.92)** and a single-patient ASL feature (`asl__original_glszm_ZoneEntropy` =
7.713206) exactly against the cached feature table.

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
- Radiomics extraction additionally depends on the external **Vamvouras** extraction module and, for
  DTI-ALPS, the external **gbarisano/alps** + **FSL** tools — neither redistributed here.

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
Final result tables (`results/tables/`) and figures (`results/figures/`) were produced by
`code/reviewer_response/` (e.g., `s4_*`/`s4_unified_fdr.py` → Table S4; `s5_ph.py` → Table S5;
`s3_ci.py`/`s_finalize.py` → Table S3; `s10_rerun.py` → Table S10; `figS1_km.py`, `make_figure1_v3.py`,
`make_timevarying_fig.py` (in pipeline/), `figS2_legend.py` → figures). These scripts were run in the
consolidated environment above; they contain absolute paths to the source study tables and require
path adjustment to re-run.
