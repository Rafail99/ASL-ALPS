from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import time
from pathlib import Path

import pandas as pd


WORKDIR = Path(os.environ.get("UCSF_PROJECT_ROOT", str(Path(__file__).resolve().parents[2])))
COMMANDS_TXT = WORKDIR / "radiomics_outputs" / "ucsf_alps" / "alps_commands.txt"
DEFAULT_OUTDIR = WORKDIR / "radiomics_outputs" / "ucsf_alps_fsl"
DEFAULT_FSLDIR = Path.home() / "fsl"


def command_sample_id(command: str) -> str:
    parts = shlex.split(command)
    if "-o" in parts:
        outdir = Path(parts[parts.index("-o") + 1])
        return outdir.name
    return f"unknown_{abs(hash(command))}"


def has_completed_alps(command: str) -> bool:
    parts = shlex.split(command)
    if "-o" not in parts:
        return False
    outdir = Path(parts[parts.index("-o") + 1])
    csv_path = outdir / "alps.stat" / "alps.csv"
    if not csv_path.exists():
        return False
    try:
        table = pd.read_csv(csv_path)
    except Exception:
        return False
    return not table.empty and pd.to_numeric(table.get("alps"), errors="coerce").notna().any()


def main() -> int:
    parser = argparse.ArgumentParser(description="Run gbarisano/FSL ALPS commands with checkpoint/resume behavior.")
    parser.add_argument("--commands", type=Path, default=COMMANDS_TXT)
    parser.add_argument("--outdir", type=Path, default=DEFAULT_OUTDIR)
    parser.add_argument("--fsldir", type=Path, default=DEFAULT_FSLDIR)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--timeout-minutes", type=int, default=75)
    args = parser.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)
    commands = [line.strip() for line in args.commands.read_text(encoding="utf-8").splitlines() if line.strip()]
    commands = commands[args.start :]
    if args.limit is not None:
        commands = commands[: args.limit]

    env = os.environ.copy()
    env["FSLDIR"] = str(args.fsldir)
    env["PATH"] = f"{args.fsldir / 'share' / 'fsl' / 'bin'}:{args.fsldir / 'bin'}:{env.get('PATH', '')}"
    env["FSLOUTPUTTYPE"] = "NIFTI_GZ"

    checkpoint = args.outdir / "gbarisano_fsl_batch.checkpoint.jsonl"
    errors = args.outdir / "gbarisano_fsl_batch.errors.jsonl"
    log = args.outdir / "gbarisano_fsl_batch.log"
    done_ids: set[str] = set()
    if checkpoint.exists():
        for line in checkpoint.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done_ids.add(json.loads(line)["sample_id"])

    with checkpoint.open("a", encoding="utf-8") as ok, errors.open("a", encoding="utf-8") as err, log.open(
        "a", encoding="utf-8"
    ) as log_handle:
        for index, command in enumerate(commands, start=args.start + 1):
            sample_id = command_sample_id(command)
            if sample_id in done_ids or has_completed_alps(command):
                payload = {"sample_id": sample_id, "status": "already_complete", "index": index}
                ok.write(json.dumps(payload) + "\n")
                ok.flush()
                done_ids.add(sample_id)
                print(f"[SKIP] {sample_id}", flush=True)
                continue
            print(f"[RUN] {index}/{len(commands) + args.start}: {sample_id}", flush=True)
            started = time.time()
            try:
                result = subprocess.run(
                    shlex.split(command),
                    cwd=WORKDIR,
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    timeout=args.timeout_minutes * 60,
                    check=False,
                )
                elapsed = time.time() - started
                log_handle.write(f"\n===== {sample_id} exit={result.returncode} elapsed={elapsed:.1f}s =====\n")
                log_handle.write(result.stdout[-12000:])
                log_handle.write("\n")
                log_handle.flush()
                if result.returncode == 0 and has_completed_alps(command):
                    payload = {"sample_id": sample_id, "status": "success", "index": index, "elapsed_seconds": elapsed}
                    ok.write(json.dumps(payload) + "\n")
                    ok.flush()
                    done_ids.add(sample_id)
                    print(f"[OK] {sample_id} {elapsed / 60:.1f} min", flush=True)
                else:
                    payload = {
                        "sample_id": sample_id,
                        "status": "failed",
                        "index": index,
                        "returncode": result.returncode,
                        "elapsed_seconds": elapsed,
                        "tail": result.stdout[-4000:],
                    }
                    err.write(json.dumps(payload) + "\n")
                    err.flush()
                    print(f"[ERROR] {sample_id} exit={result.returncode}", flush=True)
            except subprocess.TimeoutExpired as exc:
                payload = {
                    "sample_id": sample_id,
                    "status": "timeout",
                    "index": index,
                    "timeout_minutes": args.timeout_minutes,
                    "tail": (exc.stdout or "")[-4000:] if isinstance(exc.stdout, str) else "",
                }
                err.write(json.dumps(payload) + "\n")
                err.flush()
                print(f"[TIMEOUT] {sample_id}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
