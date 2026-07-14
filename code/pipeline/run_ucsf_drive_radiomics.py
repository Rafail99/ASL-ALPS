#!/usr/bin/env python3
"""
Extract Vamvouras-style radiomics from the UCSF PDGM v5 Google Drive folder.

This script is intentionally conservative for the study run:
  - includes only baseline UCSF-PDGM-*_nifti folders
  - requires clinical metadata membership
  - requires clean FLAIR, T1c, and tumor_segmentation .nii.gz files
  - excludes .partial/.aspera-ckpt-only cases and follow-up folders
  - writes a manifest, availability CSV, checkpoint JSONL, and final CSV
"""

from __future__ import annotations

import os
import argparse
import csv
import importlib.util
import json
import re
import subprocess
import sys
import time
import tempfile
from pathlib import Path
from typing import Dict

import pandas as pd
import SimpleITK as sitk
from tqdm import tqdm


WORKSPACE = Path(os.environ.get("UCSF_PROJECT_ROOT", str(Path(__file__).resolve().parents[2])))
REPO_CODE = (
    WORKSPACE
    / "Explainable-Radiomics-with-Probability-Calibration-for-Postoperative-Glioblastoma-Surveillance"
    / "code"
)
DEFAULT_DATA_ROOT = Path(os.environ.get("UCSF_PDGM_ROOT", "UCSF-PDGM-v5"))
DEFAULT_CLINICAL_FILE = Path(os.environ.get("UCSF_PDGM_METADATA", "UCSF-PDGM-metadata_v5.csv"))
DEFAULT_OUTDIR = WORKSPACE / "radiomics_outputs" / "ucsf_drive_v5_complete"
# Prefer this repo's own extraction config; fall back to the external Vamvouras
# repo's copy only if the shipped one is absent. Override with --params.
_SHIPPED_PARAMS = Path(__file__).resolve().parents[2] / "config" / "radiomics_params.yaml"
DEFAULT_PARAMS = _SHIPPED_PARAMS if _SHIPPED_PARAMS.is_file() else REPO_CODE / "radiomics_params.yaml"

UCSF_MODALITIES = {
    "ADC": "adc",
    "ASL": "asl",
    "DWI": "dwi",
    "DTI_eddy_FA": "dti_fa",
    "DTI_eddy_MD": "dti_md",
    "DTI_eddy_L1": "dti_l1",
    "DTI_eddy_L2": "dti_l2",
    "DTI_eddy_L3": "dti_l3",
    "FLAIR": "flair",
    "T1": "t1",
    "T1c": "t1ce",
    "T2": "t2",
}
REQUIRED = ("FLAIR", "T1c", "MASK")
SKIP_N4_MODALITIES = {
    "ADC",
    "ASL",
    "DWI",
    "DTI_eddy_FA",
    "DTI_eddy_MD",
    "DTI_eddy_L1",
    "DTI_eddy_L2",
    "DTI_eddy_L3",
}


def normalize_ucsf_id(value: object) -> str | None:
    match = re.search(r"UCSF-PDGM-(\d{1,4})(?!\d)", str(value))
    if not match:
        return None
    return f"UCSF-PDGM-{int(match.group(1)):04d}"


def load_vamvouras_pipeline():
    # Prefer the vendored copy (code/vendor/) so the repo is self-contained; fall back to an
    # external clone of the upstream repo under UCSF_PROJECT_ROOT only if the vendored file is gone.
    vendored = Path(__file__).resolve().parents[1] / "vendor" / "pipeline_extract_catalogue__1.py"
    module_path = vendored if vendored.is_file() else REPO_CODE / "pipeline_extract_catalogue__1.py"
    spec = importlib.util.spec_from_file_location("vamvouras_pipeline", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.UCSF_MODALITIES = UCSF_MODALITIES
    return module


def clinical_ids(path: Path, id_column: str) -> set[str]:
    df = pd.read_csv(path)
    ids = {normalize_ucsf_id(value) for value in df[id_column].dropna()}
    return {value for value in ids if value}


def files_for_sample(sample_dir: Path) -> Dict[str, Path]:
    sample_id = sample_dir.name.replace("_nifti", "")
    files = {token: sample_dir / f"{sample_id}_{token}.nii.gz" for token in UCSF_MODALITIES}
    files["MASK"] = sample_dir / f"{sample_id}_tumor_segmentation.nii.gz"
    return files


def is_complete_required(files: Dict[str, Path]) -> bool:
    return all(files[token].is_file() and files[token].stat().st_size > 0 for token in REQUIRED)


def build_manifest(data_root: Path, clinical_id_set: set[str]) -> list[dict]:
    rows = []
    for sample_dir in sorted(data_root.glob("UCSF-PDGM-*_nifti")):
        sample_id = sample_dir.name.replace("_nifti", "")
        normalized = normalize_ucsf_id(sample_id)
        if normalized != sample_id:
            # Excludes follow-up folders such as UCSF-PDGM-0391_FU016d_nifti.
            continue
        if normalized not in clinical_id_set:
            continue
        files = files_for_sample(sample_dir)
        row = {
            "sample_id": sample_id,
            "subject_id": normalized,
            "sample_dir": str(sample_dir),
            "complete_required": int(is_complete_required(files)),
            "has_partial_or_ckpt": int(
                any(sample_dir.glob("*.partial")) or any(sample_dir.glob("*.aspera-ckpt"))
            ),
        }
        for token, path in files.items():
            row[token] = int(path.is_file() and path.stat().st_size > 0)
        rows.append(row)
    return rows


def write_manifest(rows: list[dict], outdir: Path) -> Path:
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / "ucsf_drive_complete_case_manifest.csv"
    if rows:
        fieldnames = list(rows[0].keys())
    else:
        fieldnames = [
            "sample_id",
            "subject_id",
            "sample_dir",
            "complete_required",
            "has_partial_or_ckpt",
            *UCSF_MODALITIES.keys(),
            "MASK",
        ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


def processed_ids(jsonl_path: Path) -> set[str]:
    done = set()
    if not jsonl_path.exists():
        return done
    with jsonl_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            sample_id = row.get("sample_id")
            if sample_id:
                done.add(str(sample_id))
    return done


def error_ids(jsonl_path: Path) -> set[str]:
    errors = set()
    if not jsonl_path.exists():
        return errors
    with jsonl_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            sample_id = row.get("sample_id")
            if sample_id:
                errors.add(str(sample_id))
    return errors


def process_sample(vp, sample_id: str, sample_dir: Path, params_path: Path) -> dict:
    files = files_for_sample(sample_dir)
    mask_nib = vp.load_nifti(files["MASK"])
    mask_sitk = vp.to_sitk(mask_nib)
    mask_res = mask_sitk if vp.is_isotropic_1mm(mask_sitk) else vp.resample_isotropic(
        mask_sitk,
        spacing=vp.TARGET_SPACING,
        is_label=True,
    )
    mask_bin = sitk.Cast(mask_res > 0, sitk.sitkUInt8)
    if vp.count_mask_voxels(mask_bin) == 0:
        raise ValueError("empty tumor segmentation mask after resampling")

    seq_imgs = {}
    for token, path in files.items():
        if token == "MASK" or not (path.is_file() and path.stat().st_size > 0):
            continue
        img_sitk = vp.to_sitk(vp.load_nifti(path))
        if vp.APPLY_N4_DEFAULT and token not in SKIP_N4_MODALITIES:
            img_sitk = vp.n4_bias_correction(img_sitk, mask=mask_bin)
        img_res = vp.resample_to_ref(img_sitk, ref=mask_res, is_label=False)
        if vp.ZSCORE_WITHIN_MASK:
            img_res = vp.zscore_within_mask(img_res, mask_bin)
        seq_imgs[token] = img_res

    features = vp.extract_features(seq_imgs, params_path, "UCSF", sample_id, sample_id, mask_bin)
    features["roi"] = "tumor_seg"
    return features


def write_final_csv(jsonl_path: Path, csv_path: Path) -> tuple[int, int]:
    rows = []
    with jsonl_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    base_cols = ["dataset", "subject_id", "sample_id", "roi"]
    keys = set()
    for row in rows:
        keys.update(row.keys())
    fieldnames = base_cols + sorted(k for k in keys if k not in base_cols)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return len(rows), len(fieldnames)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--clinical-file", type=Path, default=DEFAULT_CLINICAL_FILE)
    parser.add_argument("--clinical-id-column", default="ID")
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument("--params", type=Path, default=DEFAULT_PARAMS)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--patient-timeout-minutes", type=int, default=25)
    parser.add_argument("--retry-errors", action="store_true")
    parser.add_argument("--worker-sample-id", default=None)
    parser.add_argument("--worker-sample-dir", type=Path, default=None)
    parser.add_argument("--worker-output", type=Path, default=None)
    args = parser.parse_args()

    if args.worker_sample_id:
        if args.worker_sample_dir is None or args.worker_output is None:
            raise ValueError("--worker-sample-dir and --worker-output are required in worker mode")
        vp = load_vamvouras_pipeline()
        vp.PARAMS_YAML = args.params
        features = process_sample(vp, args.worker_sample_id, args.worker_sample_dir, args.params)
        args.worker_output.write_text(json.dumps(features, sort_keys=True), encoding="utf-8")
        return 0

    args.outdir.mkdir(parents=True, exist_ok=True)
    lock_dir = args.outdir / ".extraction.lock"
    try:
        lock_dir.mkdir()
        (lock_dir / "started_at.txt").write_text(time.strftime("%Y-%m-%dT%H:%M:%S%z"), encoding="utf-8")
    except FileExistsError:
        print(f"Extraction lock exists: {lock_dir}", flush=True)
        print("Another extraction may already be running. Remove the lock only after confirming it is stale.", flush=True)
        return 2

    clinical_id_set = clinical_ids(args.clinical_file, args.clinical_id_column)
    manifest_rows = build_manifest(args.data_root, clinical_id_set)
    manifest_path = write_manifest(manifest_rows, args.outdir)
    run_rows = [row for row in manifest_rows if row["complete_required"]]
    if args.limit is not None:
        run_rows = run_rows[: args.limit]

    availability_path = args.outdir / "availability_report.csv"
    pd.DataFrame(manifest_rows).to_csv(availability_path, index=False)

    jsonl_path = args.outdir / "radiomics_features.checkpoint.jsonl"
    final_csv = args.outdir / "radiomics_features.csv"
    errors_path = args.outdir / "radiomics_errors.jsonl"
    done = set() if args.no_resume else processed_ids(jsonl_path)
    if not args.no_resume and not args.retry_errors:
        done.update(error_ids(errors_path))

    try:
        print(f"Clinical IDs: {len(clinical_id_set)}", flush=True)
        print(f"Manifest rows: {len(manifest_rows)}", flush=True)
        print(f"Complete required cases: {len(run_rows)}", flush=True)
        print(f"Already processed: {len(done)}", flush=True)
        print(f"Manifest: {manifest_path}", flush=True)
        print(f"Availability: {availability_path}", flush=True)
        print(f"Checkpoint: {jsonl_path}", flush=True)

        with jsonl_path.open("a", encoding="utf-8") as feature_handle, errors_path.open("a", encoding="utf-8") as error_handle:
            for row in tqdm(run_rows, desc="UCSF complete radiomics"):
                sample_id = row["sample_id"]
                if sample_id in done:
                    continue
                try:
                    with tempfile.TemporaryDirectory(prefix=f"{sample_id}_", dir=str(args.outdir)) as tmpdir:
                        worker_output = Path(tmpdir) / "features.json"
                        cmd = [
                            sys.executable,
                            str(Path(__file__).resolve()),
                            "--worker-sample-id",
                            sample_id,
                            "--worker-sample-dir",
                            str(row["sample_dir"]),
                            "--worker-output",
                            str(worker_output),
                            "--params",
                            str(args.params),
                        ]
                        subprocess.run(
                            cmd,
                            cwd=WORKSPACE,
                            check=True,
                            timeout=args.patient_timeout_minutes * 60,
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.PIPE,
                            text=True,
                        )
                        features = json.loads(worker_output.read_text(encoding="utf-8"))
                    feature_handle.write(json.dumps(features, sort_keys=True) + "\n")
                    feature_handle.flush()
                    done.add(sample_id)
                except subprocess.TimeoutExpired as exc:
                    error = {
                        "sample_id": sample_id,
                        "error": f"TimeoutExpired after {args.patient_timeout_minutes} minutes",
                        "stderr": (exc.stderr or "")[-2000:],
                    }
                    error_handle.write(json.dumps(error, sort_keys=True) + "\n")
                    error_handle.flush()
                    print(f"[TIMEOUT] {sample_id}: exceeded {args.patient_timeout_minutes} minutes; skipping", flush=True)
                except subprocess.CalledProcessError as exc:
                    error = {
                        "sample_id": sample_id,
                        "error": f"CalledProcessError exit={exc.returncode}",
                        "stderr": (exc.stderr or "")[-4000:],
                    }
                    error_handle.write(json.dumps(error, sort_keys=True) + "\n")
                    error_handle.flush()
                    print(f"[ERROR] {sample_id}: worker exited {exc.returncode}", flush=True)
                except Exception as exc:
                    error = {"sample_id": sample_id, "error": repr(exc)}
                    error_handle.write(json.dumps(error, sort_keys=True) + "\n")
                    error_handle.flush()
                    print(f"[ERROR] {sample_id}: {exc}", flush=True)

        n_rows, n_cols = write_final_csv(jsonl_path, final_csv)
        print(f"Done. Radiomics: {final_csv} ({n_rows} rows, {n_cols} columns)", flush=True)
        print(f"Errors: {errors_path}", flush=True)
        return 0
    finally:
        for child in lock_dir.iterdir():
            child.unlink()
        lock_dir.rmdir()


if __name__ == "__main__":
    raise SystemExit(main())
