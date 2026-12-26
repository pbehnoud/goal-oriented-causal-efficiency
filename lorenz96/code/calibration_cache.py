"""Write and validate regenerable reference-score caches used for certification."""
from __future__ import annotations
import json
import numpy as np
from paths import CACHE_ROOT


def save_cache(name: str, sample: dict) -> None:
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE_ROOT / f"{name}_BC.npz", S=sample["S"],
                        terminal=sample["terminal"][:, 0], maximum=sample["maximum"][:, 0],
                        metadata_json=json.dumps(sample["settings"], sort_keys=True))


def load_cache(record: dict):
    name=record["name"]
    path=CACHE_ROOT / f"{name}_BC.npz"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing B cache: {path}. Run the matching run_study.py --stage fit, "
            "or rebuild_calibration_cache.py with the intended --source. Large caches are not shipped."
        )
    data=np.load(path, allow_pickle=False)
    if "metadata_json" not in data:
        data.close()
        raise ValueError("Cache has no settings metadata; rebuild it with rebuild_calibration_cache.py")
    actual=json.loads(str(data["metadata_json"]))
    cfg=record["settings"]
    expected=dict(N=cfg["N_B"],dim=record["dim"],seed=cfg["seed_B"],dt=cfg["dt"],
                  burn=cfg["burn"],T=cfg["T"],M=record["K"]//4,
                  forcing=cfg["F"],sigma=cfg["sigma"],initial=cfg["initial"])
    mismatches=[key for key,value in expected.items() if actual.get(key)!=value]
    if mismatches:
        data.close()
        raise ValueError(f"B cache settings disagree with selected controls: {mismatches}; rebuild the cache")
    return data
