# Vendored external code

Third-party code bundled here so this repository is self-contained (no external clone required
for radiomics extraction).

## `pipeline_extract_catalogue__1.py`
The Vamvouras radiomics extraction module.

- **Source**: <https://github.com/georgeDV2002/Explainable-Radiomics-with-Probability-Calibration-for-Postoperative-Glioblastoma-Surveillance> (`code/pipeline_extract_catalogue__1.py`)
- **Pinned commit**: `f7b896614eb6122a327126eb3a3ae0d2ddd9e32f` (branch `main`)
- **License**: BSD 3-Clause — Copyright (c) 2025, georgeDV2002 — see [`LICENSE`](LICENSE)
- **Modifications**: none, except a provenance header comment at the top of the file.

`code/pipeline/run_ucsf_drive_radiomics.py` and `code/reviewer_response/sanity_check.py` import this
vendored copy by default. If it is ever removed, both scripts fall back to a clone of the upstream
repo at `$UCSF_PROJECT_ROOT/Explainable-Radiomics-...-Surveillance/code/`.

To update the vendored copy, re-fetch the file at a newer commit, keep the provenance header, and
update the pinned commit above.
