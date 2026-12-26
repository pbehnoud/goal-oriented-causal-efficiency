"""Output helpers shared by the quick examples."""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def output_directory(requested: str | Path | None = None) -> Path:
    """Create an example output directory, keeping shipped references immutable."""
    if requested is None:
        base = Path(os.environ.get("GOCE_WORKDIR") or REPOSITORY_ROOT / "work")
        requested = base / "examples"
    destination = Path(requested).expanduser().resolve()
    if destination.is_relative_to(REPOSITORY_ROOT):
        relative = destination.relative_to(REPOSITORY_ROOT)
        if "reference" in relative.parts:
            raise ValueError("Choose an output directory outside the shipped reference folders.")
    destination.mkdir(parents=True, exist_ok=True)
    return destination


def write_json(path: Path, payload: dict) -> None:
    """Write portable JSON and reject nonfinite numerical results."""
    def convert(value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(f"Cannot serialize {type(value).__name__}")

    path.write_text(
        json.dumps(payload, indent=2, allow_nan=False, default=convert) + "\n",
        encoding="utf-8",
    )
