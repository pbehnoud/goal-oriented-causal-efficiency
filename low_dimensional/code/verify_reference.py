"""Verify immutable output hashes and recompute saved-result arithmetic.

This inexpensive check generates no trajectories, bootstrap samples, or fitted
controls. It checks recorded quantities and their internal consistency.
"""
from __future__ import annotations

import csv
import hashlib
import json
import numpy as np
from scipy.stats import norm

try:
    from .paths import REFERENCE_ROOT, output_path
    from .goce_estimator import d_bern
    from .check_delivery_uncertainty import analyse
    from .check_final_certificates import verify_certificates
except ImportError:  # Direct script invocation.
    from paths import REFERENCE_ROOT, output_path
    from goce_estimator import d_bern
    from check_delivery_uncertainty import analyse
    from check_final_certificates import verify_certificates


def main():
    verified_hashes = []
    for line in (REFERENCE_ROOT / 'SHA256SUMS.txt').read_text().splitlines():
        if not line.strip():
            continue
        expected, relative = line.split(maxsplit=1)
        path = REFERENCE_ROOT / relative.lstrip('* ')
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if expected != actual:
            raise AssertionError(f'Reference file changed: {path}')
        verified_hashes.append(relative)
    endpoints = []
    calibration_count = 0
    for model, sigma in [('dyad', 1.), ('topographic', .5), ('spekf', .8)]:
        data = json.loads((REFERENCE_ROOT / f'results_final/{model}_three_split_0.json').read_text())
        fitting_source = REFERENCE_ROOT / data['source']
        assert hashlib.sha256(fitting_source.read_bytes()).hexdigest() == data['source_sha256']
        for row in data['calibration']:
            cost = .5 * .2 * np.sum(np.asarray(row['alpha'])**2) / sigma**2
            np.testing.assert_allclose(cost, row['J'], rtol=2e-13, atol=0)
            p, delta = row['p'], row['delta']
            rho = d_bern(p + delta, p) / row['J']
            eta = .5 * (norm.ppf(p + delta) - norm.ppf(p))**2 / row['J']
            np.testing.assert_allclose([rho, eta, row['F'] * eta], [row['rho'], row['eta'], rho], rtol=2e-12, atol=0)
            calibration_count += 1
            if row['goal'] in ['terminal', 'maximum'] and row['level'] in [.3, .005]:
                endpoints.append({'model': model, 'goal': row['goal'], 'p_A': row['level'],
                                  'p_B': p, 'Delta': delta, 'J': row['J'],
                                  'recomputed_rho': rho, 'saved_rho': row['rho'],
                                  'displayed_value': f'{rho:.3f}'})
    with output_path('checks/rho_endpoint_verification.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=endpoints[0].keys())
        writer.writeheader()
        writer.writerows(endpoints)
    delivery = analyse(REFERENCE_ROOT)
    assert delivery['N_comparisons'] == 18
    assert delivery['test_only_exclusions'] == 5
    assert delivery['combined_pointwise_exclusions'] == 2
    assert delivery['combined_bonferroni_exclusions'] == 0
    certificates = verify_certificates(REFERENCE_ROOT)
    assert len(certificates) == 6 and all(x['request_certified'] for x in certificates)
    result = {'status': 'PASS', 'reference_files_verified': len(verified_hashes),
              'calibrated_costs_and_efficiencies_checked': calibration_count,
              'rho_endpoint_rows': len(endpoints),
              'max_rho_saved_difference': max(abs(x['recomputed_rho']-x['saved_rho']) for x in endpoints),
              'direct_tests': delivery['N_comparisons'],
              'test_only_exclusions': delivery['test_only_exclusions'],
              'combined_pointwise_exclusions': delivery['combined_pointwise_exclusions'],
              'combined_bonferroni_exclusions': delivery['combined_bonferroni_exclusions'],
              'requested_shift_certificates_checked': len(certificates),
              'simulations_or_fits_run': False}
    output_path('checks/reference_verification.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
