#!/usr/bin/env python3
"""Validate UCSF-PDGM inputs needed for DTI-ALPS tensor fitting."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pandas as pd


WORKSPACE = Path(__file__).resolve().parent
DATA_ROOT = Path(
    "/Users/rafaelchristodoulou/Library/CloudStorage/"
    "GoogleDrive-rafaelchristodoulou1999@gmail.com/My Drive/USCF Database/"
    "PKG_UCSF_PDGM_Version_5/UCSF-PDGM-v5"
)
MANIFEST = (
    WORKSPACE
    / "radiomics_outputs"
    / "ucsf_drive_v5_complete_with_dti"
    / "ucsf_drive_complete_case_manifest.csv"
)
BVAL = WORKSPACE / "alps_inputs" / "UCSF-PDGM_DTI.bval"
SHARED_BVEC = WORKSPACE / "alps_inputs" / "UCSF-PDGM_DTI.bvec"
OUT = WORKSPACE / "radiomics_outputs" / "ucsf_alps" / "alps_input_manifest.csv"


def load_gradients() -> tuple[np.ndarray, np.ndarray]:
    bvals = np.loadtxt(BVAL)
    shared_bvecs = np.loadtxt(SHARED_BVEC)
    if shared_bvecs.shape[0] != 3 and shared_bvecs.shape[1] == 3:
        shared_bvecs = shared_bvecs.T
    if shared_bvecs.shape[0] != 3:
        raise ValueError(f"Expected shared bvecs to be 3 x N, got {shared_bvecs.shape}")
    if bvals.ndim != 1:
        bvals = bvals.reshape(-1)
    if bvals.shape[0] != shared_bvecs.shape[1]:
        raise ValueError(f"bval/bvec length mismatch: {bvals.shape[0]} vs {shared_bvecs.shape[1]}")
    return bvals, shared_bvecs


def main() -> int:
    bvals, shared_bvecs = load_gradients()
    manifest = pd.read_csv(MANIFEST)
    samples = manifest.loc[manifest["complete_required"] == 1, "sample_id"].tolist()

    rows = []
    for sample_id in samples:
        sample_dir = DATA_ROOT / f"{sample_id}_nifti"
        dti = sample_dir / f"{sample_id}_DTI_eddy_noreg.nii.gz"
        rotated_bvecs = sample_dir / f"{sample_id}_DTI_eddy.eddy_rotated_bvecs"
        row = {
            "sample_id": sample_id,
            "dti_eddy_noreg": str(dti),
            "rotated_bvecs": str(rotated_bvecs),
            "has_dti_eddy_noreg": int(dti.is_file() and dti.stat().st_size > 0),
            "has_rotated_bvecs": int(rotated_bvecs.is_file() and rotated_bvecs.stat().st_size > 0),
            "dti_size_bytes": dti.stat().st_size if dti.is_file() else 0,
            "rotated_bvecs_shape": "",
            "ready_for_tensor_fit": 0,
        }
        try:
            if row["has_rotated_bvecs"]:
                bvecs = np.loadtxt(rotated_bvecs)
                if bvecs.shape[0] != 3 and bvecs.shape[1] == 3:
                    bvecs = bvecs.T
                row["rotated_bvecs_shape"] = f"{bvecs.shape[0]}x{bvecs.shape[1]}"
            row["ready_for_tensor_fit"] = int(
                row["has_dti_eddy_noreg"]
                and row["has_rotated_bvecs"]
                and row["rotated_bvecs_shape"] == f"3x{bvals.shape[0]}"
            )
        except Exception as exc:  # Keep the manifest complete even if one case is odd.
            row["error"] = repr(exc)
        rows.append(row)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "sample_id",
        "dti_eddy_noreg",
        "rotated_bvecs",
        "has_dti_eddy_noreg",
        "has_rotated_bvecs",
        "dti_size_bytes",
        "rotated_bvecs_shape",
        "ready_for_tensor_fit",
        "error",
    ]
    with OUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    ready = sum(row["ready_for_tensor_fit"] for row in rows)
    print(f"bvals={bvals.shape[0]} unique_bvals={sorted(set(map(int, bvals.tolist())))}")
    print(f"shared_bvecs={shared_bvecs.shape[0]}x{shared_bvecs.shape[1]}")
    print(f"complete_cases={len(samples)} ready_for_tensor_fit={ready}")
    print(f"manifest={OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
