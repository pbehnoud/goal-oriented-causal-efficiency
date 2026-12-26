#!/usr/bin/env python3
"""Print reproducibility-relevant software details without importing simulators."""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys


def environment():
    packages = {}
    for name in ("numpy", "scipy", "numba", "llvmlite", "matplotlib", "PyMuPDF"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "logical_cpu_count": os.cpu_count(),
        "packages": packages,
        "thread_settings": {
            name: os.environ.get(name)
            for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Also save this JSON to a file")
    args = parser.parse_args()
    text = json.dumps(environment(), indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    sys.stdout.write(text)


if __name__ == "__main__":
    main()
