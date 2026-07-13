#!/usr/bin/env python3
"""Build a tumor-aware ALPS eligibility manifest for UCSF-PDGM."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd


WORKSPACE = Path(__file__).resolve().parent
DATA_ROOT = Path(
    "/Users/rafaelchristodoulou/Library/CloudStorage/"
    "GoogleDrive-rafaelchristodoulou1999@gmail.com/My Drive/USCF Database/"
    "PKG_UCSF_PDGM_Version_5/UCSF-PDGM-v5"
)
ALPS_INPUT_MANIFEST = WORKSPACE / "radiomics_outputs" / "ucsf_alps" / "alps_input_manifest.csv"
OUT = WORKSPACE / "radiomics_outputs" / "ucsf_alps" / "tumor_aware_alps_manifest.csv"

# Literature-reported JHU-ICBM-FA 1 mm voxel centers for ALPS ROIs:
# left SCR, left SLF, right SCR, right SLF. These are scaled into the UCSF
# common 240 x 240 x 155 resampled image grid used by FLAIR, FA, and masks.
JHU_SHAPE = np.array([182, 218, 182], dtype=float)
UCSF_SHAPE = np.array([240, 240, 155], dtype=float)
JHU_ROI_CENTERS = {
    "left_scr_proj": np.array([116, 110, 99], dtype=float),
    "left_slf_assoc": np.array([128, 110, 99], dtype=float),
    "right_scr_proj": np.array([64, 110, 99], dtype=float),
    "right_slf_assoc": np.array([52, 110, 99], dtype=float),
}


def scale_center(center: np.ndarray) -> tuple[int, int, int]:
    scaled = center * ((UCSF_SHAPE - 1) / (JHU_SHAPE - 1))
    return tuple(int(round(v)) for v in scaled)


def spherical_mask(shape: tuple[int, int, int], center: tuple[int, int, int], radius: float) -> np.ndarray:
    x0, y0, z0 = center
    x_min = max(0, int(np.floor(x0 - radius)))
    x_max = min(shape[0], int(np.ceil(x0 + radius)) + 1)
    y_min = max(0, int(np.floor(y0 - radius)))
    y_max = min(shape[1], int(np.ceil(y0 + radius)) + 1)
    z_min = max(0, int(np.floor(z0 - radius)))
    z_max = min(shape[2], int(np.ceil(z0 + radius)) + 1)

    mask = np.zeros(shape, dtype=bool)
    xs, ys, zs = np.ogrid[x_min:x_max, y_min:y_max, z_min:z_max]
    local = (xs - x0) ** 2 + (ys - y0) ** 2 + (zs - z0) ** 2 <= radius**2
    mask[x_min:x_max, y_min:y_max, z_min:z_max] = local
    return mask


def make_rois(shape: tuple[int, int, int], roi_radius: float, safety_margin: float) -> tuple[dict, dict]:
    direct = {}
    margin = {}
    for name, center in JHU_ROI_CENTERS.items():
        ucsf_center = scale_center(center)
        direct[name] = spherical_mask(shape, ucsf_center, roi_radius)
        margin[name] = spherical_mask(shape, ucsf_center, roi_radius + safety_margin)
    return direct, margin


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roi-radius-mm", type=float, default=3.0)
    parser.add_argument("--safety-margin-mm", type=float, default=5.0)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--input-manifest", type=Path, default=ALPS_INPUT_MANIFEST)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    alps_inputs = pd.read_csv(args.input_manifest)
    alps_inputs = alps_inputs[alps_inputs["ready_for_tensor_fit"] == 1].copy()
    shape = tuple(int(v) for v in UCSF_SHAPE.tolist())
    direct_rois, margin_rois = make_rois(shape, args.roi_radius_mm, args.safety_margin_mm)
    centers = {name: scale_center(center) for name, center in JHU_ROI_CENTERS.items()}

    rows = []
    for sample_id in alps_inputs["sample_id"].tolist():
        seg_path = args.data_root / f"{sample_id}_nifti" / f"{sample_id}_tumor_segmentation.nii.gz"
        row = {
            "sample_id": sample_id,
            "tumor_segmentation": str(seg_path),
            "roi_radius_mm": args.roi_radius_mm,
            "safety_margin_mm": args.safety_margin_mm,
            "has_tumor_segmentation": int(seg_path.is_file() and seg_path.stat().st_size > 0),
            "exclude_direct_overlap": 0,
            "exclude_margin_overlap": 0,
            "exclude_recommended": 0,
            "exclude_reason": "",
        }
        for name, center in centers.items():
            row[f"{name}_center_ijk"] = ",".join(str(v) for v in center)

        try:
            tumor = np.asanyarray(nib.load(str(seg_path)).dataobj) > 0
            if tumor.shape != shape:
                raise ValueError(f"unexpected tumor mask shape {tumor.shape}, expected {shape}")

            direct_overlap_names = []
            margin_overlap_names = []
            for name in direct_rois:
                direct_count = int(np.count_nonzero(tumor & direct_rois[name]))
                margin_count = int(np.count_nonzero(tumor & margin_rois[name]))
                row[f"{name}_direct_overlap_voxels"] = direct_count
                row[f"{name}_margin_overlap_voxels"] = margin_count
                if direct_count > 0:
                    direct_overlap_names.append(name)
                if margin_count > 0:
                    margin_overlap_names.append(name)

            row["exclude_direct_overlap"] = int(bool(direct_overlap_names))
            row["exclude_margin_overlap"] = int(bool(margin_overlap_names))
            row["exclude_recommended"] = row["exclude_margin_overlap"]
            if margin_overlap_names:
                row["exclude_reason"] = "tumor within ALPS ROI safety margin: " + ";".join(margin_overlap_names)
            elif direct_overlap_names:
                row["exclude_reason"] = "tumor overlaps ALPS ROI: " + ";".join(direct_overlap_names)
        except Exception as exc:
            row["exclude_recommended"] = 1
            row["exclude_reason"] = f"QC failure: {exc!r}"
        rows.append(row)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row.keys()})
    leading = [
        "sample_id",
        "has_tumor_segmentation",
        "exclude_recommended",
        "exclude_margin_overlap",
        "exclude_direct_overlap",
        "exclude_reason",
        "roi_radius_mm",
        "safety_margin_mm",
        "tumor_segmentation",
    ]
    fieldnames = leading + [name for name in fieldnames if name not in leading]
    with args.out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    direct_excluded = sum(row["exclude_direct_overlap"] for row in rows)
    margin_excluded = sum(row["exclude_margin_overlap"] for row in rows)
    recommended_excluded = sum(row["exclude_recommended"] for row in rows)
    print(f"alps_input_ready={len(rows)}")
    print(f"direct_roi_overlap_excluded={direct_excluded}")
    print(f"safety_margin_overlap_excluded={margin_excluded}")
    print(f"recommended_excluded={recommended_excluded}")
    print(f"recommended_eligible={len(rows) - recommended_excluded}")
    print(f"manifest={args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
