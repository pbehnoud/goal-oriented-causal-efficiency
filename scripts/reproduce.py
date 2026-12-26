#!/usr/bin/env python3
"""Regenerate numerical figures/tables from saved outputs; never run simulations."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("archived", "generated"), default="archived",
                        help="archived reads shipped evidence; generated reads a completed new study")
    parser.add_argument("--study", choices=("all", "low_dimensional", "lorenz96"), default="all")
    parser.add_argument("--workdir", type=Path, help="Override the shared GOCE_WORKDIR base")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing them")
    args = parser.parse_args()
    env = os.environ.copy()
    env.setdefault("MPLBACKEND", "Agg")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    env.setdefault("NUMBA_NUM_THREADS", "1")
    if args.workdir:
        env["GOCE_WORKDIR"] = str(args.workdir.expanduser().resolve())
    studies = ("low_dimensional", "lorenz96") if args.study == "all" else (args.study,)
    source = "reference" if args.mode == "archived" else "work"
    for study in studies:
        driver = ROOT / "experiments" / study / "code" / "reproduce_assets.py"
        command = [sys.executable, str(driver), "--source", source]
        print(f"[{study}]", " ".join(command), flush=True)
        if not args.dry_run:
            subprocess.run(command, cwd=ROOT, env=env, check=True)
    if not args.dry_run:
        print("Saved-output postprocessing complete. No simulations or control fitting were run.")


if __name__ == "__main__":
    main()
