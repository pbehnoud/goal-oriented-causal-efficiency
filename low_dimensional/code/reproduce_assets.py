"""Rebuild low-dimensional paper tables and figures from saved results only.

No trajectories, controls, calibration roots, or bootstrap samples are generated.
The two illustrative PDF figures are copied from their immutable publication
assets. The optional illustration generators are separate commands.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil

try:
    from .paths import WORK_ROOT, REFERENCE_ROOT, input_root, prepare_workdir
    from . import make_submission_assets, make_figure_additions
except ImportError:  # Direct script invocation.
    from paths import WORK_ROOT, REFERENCE_ROOT, input_root, prepare_workdir
    import make_submission_assets
    import make_figure_additions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', choices=['reference', 'work'], default='reference',
                        help='Use one complete input set; no reference/work mixing.')
    args = parser.parse_args()
    source = input_root(args.source)
    required = [f'results_final/{model}_three_split_0.json'
                for model in ['dyad', 'topographic', 'spekf']]
    required += [f'results/{model}_calibrated_directions.json'
                 for model in ['dyad', 'topographic', 'spekf']]
    required += ['results_final/topographic_three_split_1.json',
                 'results_final/topographic_three_split_2.json',
                 'results_final/nested_initial.json',
                 'results_final/certified_targets.json',
                 'results_final/full_grid_spekf.json',
                 'results_final/analytic_checks.json']
    missing = [str(source / name) for name in required if not (source / name).is_file()]
    if missing:
        parser.error('The selected result set is incomplete:\n' + '\n'.join(missing))
    prepare_workdir()
    make_submission_assets.main(args.source)
    make_figure_additions.main(args.source)
    figures = []
    for name in ['fig_goalgrid.pdf', 'fig_trajectories.pdf']:
        src = REFERENCE_ROOT / 'illustrations' / name
        dst = WORK_ROOT / 'figures_added' / name
        shutil.copyfile(src, dst)
        figures.append({'file': str(dst.relative_to(WORK_ROOT)),
                        'source': 'reference/illustrations/' + name,
                        'sha256': hashlib.sha256(dst.read_bytes()).hexdigest()})
    inputs = {}
    for folder in ['results', 'results_final']:
        for path in sorted((source / folder).glob('*.json')):
            inputs[str(path.relative_to(source))] = hashlib.sha256(path.read_bytes()).hexdigest()
    record = {'input_set': args.source, 'input_sha256': inputs,
              'illustrations': figures, 'simulations_run': False,
              'fitting_or_recalibration_run': False,
              'statistical_intervals': 'Read from the selected saved results; endpoint family adjustment and delivery-error arithmetic are recomputed.'}
    (WORK_ROOT / 'checks' / 'asset_sources.json').write_text(json.dumps(record, indent=2) + '\n')
    print(f'Generated tables: {WORK_ROOT / "tables_final"}')
    print(f'Generated figures: {WORK_ROOT / "figures_final"} and {WORK_ROOT / "figures_added"}')
    print('The shipped reference files were not modified.')


if __name__ == '__main__':
    main()
