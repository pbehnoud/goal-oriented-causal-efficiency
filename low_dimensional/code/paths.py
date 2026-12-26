"""Paths for immutable reference data and user-selected generated outputs.

GOCE_WORKDIR is a shared base directory. This study uses its low_dimensional/
subdirectory. GOCE_INPUTS selects work (the default) or reference for drivers
that consume previously fitted controls. No driver silently falls back between
fresh and archived inputs. Asset rebuilding also selects one explicit source.
"""
from __future__ import annotations

import os
from pathlib import Path

STUDY_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
REFERENCE_ROOT = STUDY_ROOT / 'reference'
WORK_BASE = Path(os.environ.get('GOCE_WORKDIR', REPOSITORY_ROOT / 'work')).expanduser().resolve()
WORK_ROOT = WORK_BASE / 'low_dimensional'


def _relative_path(value: str | Path) -> Path:
    path = Path(value)
    if path.is_absolute() or '..' in path.parts:
        raise ValueError(f'Expected a study-relative path: {value}')
    return path


def output_directory(path: str | Path) -> Path:
    """Create an output directory, refusing writes into shipped reference data."""
    target = Path(path).expanduser().resolve()
    if target == REFERENCE_ROOT.resolve() or REFERENCE_ROOT.resolve() in target.parents:
        raise ValueError(f'Reference data are immutable; choose a work directory: {target}')
    target.mkdir(parents=True, exist_ok=True)
    return target


def output_path(relative: str | Path) -> Path:
    target = WORK_ROOT / _relative_path(relative)
    output_directory(target.parent)
    return target


def input_root(source: str) -> Path:
    if source == 'reference':
        return REFERENCE_ROOT
    if source == 'work':
        return WORK_ROOT
    raise ValueError('An entire result set must use source=reference or source=work.')


def input_path(relative: str | Path, source: str | None = None) -> Path:
    rel = _relative_path(relative)
    mode = source or os.environ.get('GOCE_INPUTS', 'work')
    if mode not in {'reference', 'work'}:
        raise ValueError('GOCE_INPUTS must be reference or work; no automatic fallback is used.')
    path = input_root(mode) / rel
    if not path.is_file():
        raise FileNotFoundError(f'Required {mode} input missing: {path}')
    return path


def source_name(path: str | Path) -> str:
    """Record an input's role without binding results to a checkout location."""
    path = Path(path).resolve()
    for root, prefix in [(REFERENCE_ROOT, 'reference'), (WORK_ROOT, 'work')]:
        try:
            return str(Path(prefix) / path.relative_to(root.resolve()))
        except ValueError:
            pass
    return str(path)


def prepare_workdir() -> Path:
    for folder in ['results', 'results_final', 'cache', 'checks', 'tables_final',
                   'figures_final', 'figures_added']:
        output_directory(WORK_ROOT / folder)
    return WORK_ROOT


def configure_numba_cache() -> None:
    if 'NUMBA_CACHE_DIR' not in os.environ:
        cache = output_directory(WORK_ROOT / 'cache' / 'numba')
        os.environ['NUMBA_CACHE_DIR'] = str(cache)


def configure_matplotlib_cache() -> None:
    if 'MPLCONFIGDIR' not in os.environ:
        cache = output_directory(WORK_ROOT / 'cache' / 'matplotlib')
        os.environ['MPLCONFIGDIR'] = str(cache)
