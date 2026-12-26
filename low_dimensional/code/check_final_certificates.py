"""Recompute the six saved requested-shift certificates without SDE simulation.

The optional --coverage flag repeats the original paired-binomial diagnostic.
That diagnostic does not replace the finite-sample coverage argument in the paper.
The old whole-historical-archive checksum stage is intentionally omitted: this
repository ships only relevant outputs, checked by verify_reference.py instead.
"""
from __future__ import annotations

import argparse
import json
import numpy as np
from scipy.stats import norm, beta

try:
    from .goce_estimator import d_bern
    from .ray_inference import binomial_interval
    from .paths import REFERENCE_ROOT, input_root, output_path
except ImportError:  # Direct script invocation.
    from goce_estimator import d_bern
    from ray_inference import binomial_interval
    from paths import REFERENCE_ROOT, input_root, output_path


def verify_certificates(root=REFERENCE_ROOT):
    source = json.loads((root / 'results_final/certified_targets.json').read_text())
    verified = []
    for row in source['results']:
        sigma = {'dyad': 1., 'topographic': .5, 'spekf': .8}[row['model']]
        cost = .5 * .2 * np.sum(np.asarray(row['alpha'])**2) / sigma**2
        np.testing.assert_allclose(cost, row['J'], rtol=2e-13, atol=0)
        test = row['test']
        n = test['N']
        marginal_error = .05 / 12
        pl, pu = binomial_interval(test['baseline_events'], n, marginal_error)
        ql, qu = binomial_interval(test['controlled_events'], n, marginal_error)
        np.testing.assert_allclose([pl, pu, ql, qu], test['marginal_rectangle'], rtol=1e-13, atol=0)
        delta = row['delta']
        passed = ql - pu >= delta
        if passed:
            if pu + delta >= .5:
                raise ValueError('This saved rare-event calculation requires p_U + Delta < 1/2.')
            rho = d_bern(pu + delta, pu) / cost
            eta = .5 * (norm.ppf(pu + delta) - norm.ppf(pu))**2 / cost
            np.testing.assert_allclose(rho, row['rho_requested_lower'], rtol=2e-12, atol=0)
            np.testing.assert_allclose(eta, row['eta_requested_lower'], rtol=2e-12, atol=0)
            pp = np.linspace(max(pl, 1e-9), pu, 100)
            assert all(d_bern(p + delta, p) >= rho * cost - 1e-14 for p in pp)
            assert all(.5 * (norm.ppf(p + delta) - norm.ppf(p))**2 >= eta * cost - 1e-14 for p in pp)
        else:
            rho = eta = None
            if row['rho_requested_lower'] is not None or row['eta_requested_lower'] is not None:
                raise AssertionError('A failed requested-shift check has a saved positive bound.')
        verified.append({'model': row['model'], 'label': row['label'],
                         'request_certified': bool(passed),
                         'delivery_lower': float((ql - pu) / delta),
                         'rho_lower': rho, 'eta_lower': eta})
    return verified


def paired_coverage_diagnostic():
    rng = np.random.default_rng(490001)
    coverage = []
    for p, q, n in [(.005, .0075, 500), (.005, .0075, 10000), (.3, .45, 500)]:
        nrep = 10000
        counts = rng.multinomial(n, [p, q - p, 1 - q], size=nrep)
        k0 = counts[:, 0]
        k1 = counts[:, 0] + counts[:, 1]
        lo0 = np.where(k0 == 0, 0, beta.ppf(.0125, k0, n - k0 + 1))
        hi0 = np.where(k0 == n, 1, beta.ppf(.9875, k0 + 1, n - k0))
        lo1 = np.where(k1 == 0, 0, beta.ppf(.0125, k1, n - k1 + 1))
        hi1 = np.where(k1 == n, 1, beta.ppf(.9875, k1 + 1, n - k1))
        cover = (lo0 <= p) & (p <= hi0) & (lo1 <= q) & (q <= hi1)
        coverage.append({'p': p, 'q': q, 'N': n, 'replicates': nrep,
                         'joint_coverage': float(cover.mean())})
    return coverage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', choices=['reference', 'work'], default='reference')
    parser.add_argument('--coverage', action='store_true', help='Run the seeded paired-binomial diagnostic; no SDE simulation.')
    args = parser.parse_args()
    result = {'status': 'PASS', 'input_set': args.source,
              'certificates': verify_certificates(input_root(args.source)),
              'paired_binomial_coverage': paired_coverage_diagnostic() if args.coverage else [],
              'sde_simulations_run': False}
    output_path('checks/certificate_checks.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
