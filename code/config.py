"""Central path configuration for the analysis scripts.

No machine-specific absolute paths are hard-coded; every script resolves its data locations from
these environment variables (with sensible defaults). Set whichever you need before running:

    UCSF_PROJECT_ROOT   Root holding the assembled study tables / intermediate outputs, i.e. the
                        `radiomics_outputs/` tree. Defaults to the repository root, so placing (or
                        symlinking) `radiomics_outputs/` at the repo root works with no config.
    UCSF_PDGM_ROOT      Root of the UCSF-PDGM v5 imaging from TCIA — the `UCSF-PDGM-v5` folder of
                        per-subject `*_nifti/` directories. Needed only for feature extraction and
                        segmentation-based steps.
    UCSF_PDGM_METADATA  Path to `UCSF-PDGM-metadata_v5.csv`. Needed only for cohort assembly.
    UCSF_STUDY_DATA_PATH  (optional) direct path to the assembled study CSV, overriding the default
                        under UCSF_PROJECT_ROOT.

Example:
    export UCSF_PROJECT_ROOT=/data/asl_alps
    export UCSF_PDGM_ROOT=/data/UCSF-PDGM-v5
    export UCSF_PDGM_METADATA=/data/UCSF-PDGM-metadata_v5.csv
"""
import os
from pathlib import Path

PROJECT_ROOT = Path(os.environ.get("UCSF_PROJECT_ROOT", str(Path(__file__).resolve().parents[1])))
UCSF_PDGM_ROOT = Path(os.environ.get("UCSF_PDGM_ROOT", "UCSF-PDGM-v5"))
UCSF_PDGM_METADATA = Path(os.environ.get("UCSF_PDGM_METADATA", "UCSF-PDGM-metadata_v5.csv"))
STUDY_TABLES = PROJECT_ROOT / "radiomics_outputs" / "study_tables"
