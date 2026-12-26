"""Audit delivery error using saved, independent B-calibration and C-test results.

No simulation, control selection, or re-calibration occurs here. The joint
standard error is a first-order, fixed-goal diagnostic conditional on fitting A,
not a finite-sample certificate. Historical JSON inputs are never modified.
"""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import norm

try:
    from .paths import WORK_ROOT, REFERENCE_ROOT, input_root, output_directory, prepare_workdir, configure_matplotlib_cache
except ImportError:  # Direct script invocation.
    from paths import WORK_ROOT, REFERENCE_ROOT, input_root, output_directory, prepare_workdir, configure_matplotlib_cache
ROOT = REFERENCE_ROOT
MODELS = ('dyad', 'topographic', 'spekf')
NAMES = {'dyad': 'Dyad', 'topographic': 'Topographic', 'spekf': 'SPEKF-type'}


def short_label(label: str) -> str:
    return label.replace('terminal_', 'T ').replace('maximum_', 'M ').replace('occupation_', 'O ')


def analyse(root: Path = ROOT) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    hashes: dict[str, str] = {}
    for model in MODELS:
        path = root / 'results_final' / f'{model}_three_split_0.json'
        hashes[str(path.relative_to(root))] = hashlib.sha256(path.read_bytes()).hexdigest()
        data = json.loads(path.read_text())
        calibration = {x['label']: x for x in data['calibration']}
        nb = int(data['N_calibration'])
        for test in data['test']:
            cal = calibration[test['label']]
            delta, slope = float(cal['delta']), float(cal['derivative'])
            if delta <= 0 or slope == 0 or cal['scale'] <= 0:
                raise ValueError('An interior regular positive crossing is required.')
            se_b = abs(slope) * float(cal['scale_se'])
            se_c = float(test['uplift_se'])
            se_bc = math.hypot(se_b, se_c)
            error = float(test['uplift']) - delta
            lo, hi = map(float, test['uplift_fraction_ci95'])
            # Check the stored test-only interval and scaling conventions.
            np.testing.assert_allclose([lo, hi],
                (test['uplift'] + np.array([-1., 1.]) * 1.96 * se_c) / delta,
                rtol=1e-12, atol=1e-13)
            np.testing.assert_allclose(test['uplift_fraction'], test['uplift']/delta, rtol=1e-12)
            # For an empirical root, sample Cov(U,G-p)/N = delta*(1-p)/(N-1).
            # This verifies why log-efficiency uncertainty is not delivery uncertainty.
            p, s = float(cal['p']), float(cal['scale'])
            zp, zq = norm.ppf([p, p + delta])
            a_eta = 2.0*(1.0/norm.pdf(zq) - 1.0/norm.pdf(zp))/(zq-zp)
            variance_baseline = a_eta*a_eta*p*(1.0-p)/(nb-1)
            variance_cost = 4.0*cal['scale_se']**2/(s*s)
            covariance_term = 4.0*a_eta*delta*(1.0-p)/(s*slope*(nb-1))
            variance_eta = variance_baseline+variance_cost+covariance_term
            np.testing.assert_allclose(variance_eta, cal['log_eta_se']**2,
                rtol=1e-9, atol=1e-13)
            rows.append(dict(model=model, label=test['label'], delta=delta,
                uplift_fraction=test['uplift_fraction'],
                test_ci95_fraction=[lo,hi], test_interval_excludes_one=bool(lo>1 or hi<1),
                calibration_se_fraction=se_b/delta, test_se_fraction=se_c/delta,
                combined_se_fraction=se_bc/delta, test_only_z=error/se_c,
                combined_z=error/se_bc, log_eta_se=cal['log_eta_se'],
                log_eta_variance_terms=dict(baseline=variance_baseline,cost=variance_cost,
                                            covariance=covariance_term,total=variance_eta)))
    critical = float(norm.ppf(1.0 - .05/(2*len(rows))))
    report = dict(source_hashes=hashes, rows=rows,
        N_comparisons=len(rows), test_only_exclusions=sum(r['test_interval_excludes_one'] for r in rows),
        combined_pointwise_exclusions=sum(abs(r['combined_z'])>1.96 for r in rows),
        bonferroni_critical_z=critical,
        combined_bonferroni_exclusions=sum(abs(r['combined_z'])>critical for r in rows),
        max_abs_combined_z=max(abs(r['combined_z']) for r in rows),
        scope='First-order conditional-on-A B-plus-C diagnostic; not a finite-sample certificate. '
              'The 18 goals share paths, so exclusion counts are not independent binomial trials.',
        new_simulations=False, changed_controls=False)
    # Exclusion counts are outcomes; new independent runs may change them.
    return report


def write_tables(root: Path = ROOT, output: Path = WORK_ROOT) -> dict[str, Any]:
    report = analyse(root)
    out = output_directory(output/'tables_final')
    output_directory(output/'results_final')
    def save_table(name: str, columns: str, header: str, lines: list[str]) -> None:
        text = '\\begin{tabular}{'+columns+'}\n\\toprule\n'+header+' \\\\\n\\midrule\n'
        text += '\n'.join(lines)+'\n\\bottomrule\n\\end{tabular}\n'
        (out/name).write_text(text)
    combined=[]
    for k,model in enumerate(MODELS):
        if k: combined.append('\\midrule')
        data=json.loads((root/'results_final'/f'{model}_three_split_0.json').read_text())
        rows={r['label']:r for r in report['rows'] if r['model']==model}
        direct=[]
        for test in data['test']:
            row=rows[test['label']]
            lo,hi=row['test_ci95_fraction']
            value=f"{row['uplift_fraction']:.3f}"
            if row['test_interval_excludes_one']:value+=r'$^{\dagger}$'
            # Preserve downward rounding for the actual achieved-shift lower bound.
            lower=math.floor(test['eta_lower_at_achieved_shift']*1000)/1000
            direct.append(' & '.join([short_label(test['label']),str(test['baseline_events']),
                str(test['controlled_events']),value,f'$[{lo:.4f},{hi:.4f}]$',f'{lower:.3f}'])+r' \\')
            combined.append(' & '.join([NAMES[model],short_label(test['label']),
                f"{row['uplift_fraction']:.3f}",f"{row['calibration_se_fraction']:.4f}",
                f"{row['test_se_fraction']:.4f}",f"{row['combined_z']:.2f}"])+r' \\')
        save_table(f'direct_{model}.tex','lrrrrr',
            r'Goal/setting & $n_0$ & $n_1$ & Uplift/$\Delta$ & 95\% interval & $L_{\eta,\rm ach}$',direct)
    save_table('combined_delivery.tex','llrrrr',
        r'Model & Goal/setting & Uplift/$\Delta$ & $\widehat\sigma_B/\Delta$ & $\widehat\sigma_C/\Delta$ & $z_{BC}$',combined)
    (output/'results_final/delivery_uncertainty_check.json').write_text(json.dumps(report,indent=2))
    return report


if __name__ == '__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',choices=['reference','work'],default='reference')
    args=parser.parse_args()
    result=write_tables(input_root(args.source))
    print(json.dumps({k:v for k,v in result.items() if k not in ('rows','source_hashes')},indent=2))
    for r in result['rows']:
        print(r['model'],r['label'],f"z_C={r['test_only_z']:.4f}",f"z_BC={r['combined_z']:.4f}")
