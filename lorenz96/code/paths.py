"""Portable study paths; recorded reference evidence is never an output target."""
from __future__ import annotations

import os
from pathlib import Path
import platform

STUDY_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = STUDY_ROOT.parents[1]
REFERENCE_ROOT = STUDY_ROOT / "reference"
WORK_BASE = Path(os.environ.get("GOCE_WORKDIR", REPO_ROOT / "work")).expanduser().resolve()
WORK_ROOT = WORK_BASE / "lorenz96"
CODE_ROOT = STUDY_ROOT / "code"
CACHE_ROOT = WORK_ROOT / "cache"

if WORK_ROOT == REFERENCE_ROOT or REFERENCE_ROOT in WORK_ROOT.parents:
    raise ValueError("GOCE_WORKDIR must not write inside the shipped reference directory")

# The archived runs used eight Numba workers. A smaller explicit setting is valid
# because path seeds do not depend on thread scheduling.
os.environ.setdefault("NUMBA_NUM_THREADS", str(min(8, os.cpu_count() or 1)))
os.environ.setdefault("NUMBA_CACHE_DIR", str(CACHE_ROOT / "numba"))
os.environ.setdefault("MPLCONFIGDIR", str(CACHE_ROOT / "matplotlib"))


def ensure_workdirs() -> Path:
    for name in ("results", "checks", "logs", "pilot", "figures", "tables", "latex", "cache"):
        (WORK_ROOT / name).mkdir(parents=True, exist_ok=True)
    return WORK_ROOT


def output_path(relative: str | Path) -> Path:
    path = WORK_ROOT / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def source_root(source: str) -> Path:
    if source == "reference":
        return REFERENCE_ROOT
    if source == "work":
        return WORK_ROOT
    raise ValueError("source must be 'reference' or 'work'")


def input_path(relative: str | Path, *, source: str = "work") -> Path:
    """Read from exactly one selected source; never silently mix result sets."""
    path = source_root(source) / relative
    if not path.is_file():
        raise FileNotFoundError(f"Missing {source} input: {path}. See the study README for its generating driver.")
    return path


def add_source_argument(parser, *, required: bool = False, default: str = "work"):
    parser.add_argument("--source", choices=("reference", "work"), required=required,
                        default=None if required else default,
                        help="Read shipped reference evidence or this GOCE_WORKDIR run; outputs always go to work.")


def peak_rss_mib() -> float:
    """Peak process RSS in MiB on Linux/macOS (including WSL on Windows)."""
    try:
        import resource
    except ImportError as exc:
        raise RuntimeError("Study memory measurements require Linux, macOS, or WSL.") from exc
    raw = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return raw / (1024 ** 2 if platform.system() == "Darwin" else 1024)
