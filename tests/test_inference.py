"""Small deterministic/statistical checks of the public estimation interfaces.

The coverage tests enumerate finite binomial/multinomial outcomes; they do not
run an expensive simulation-based coverage study.
"""
import math
import unittest

import numpy as np
from scipy.stats import binom, multinomial, norm

from examples.calibration_demo import gaussian_sample, requested_efficiency_bounds
from examples.gaussian_costs import GaussianModel
from experiments.low_dimensional.code.goce_estimator import EmpiricalGOCE, d_bern, gaussian_bound
from experiments.low_dimensional.code.ray_inference import audit_pair, binomial_interval, calibrate


class EstimationInterfaceTests(unittest.TestCase):
    def test_bernoulli_orientation_and_endpoints(self):
        p, q = 0.2, 0.4
        expected = q * math.log(q / p) + (1 - q) * math.log((1 - q) / (1 - p))
        self.assertAlmostEqual(d_bern(q, p), expected, delta=1e-15)
        self.assertNotAlmostEqual(d_bern(q, p), d_bern(p, q), places=7)
        self.assertAlmostEqual(d_bern(0, p), -math.log1p(-p), delta=1e-15)
        self.assertAlmostEqual(d_bern(1, p), -math.log(p), delta=1e-15)
        self.assertAlmostEqual(gaussian_bound(p, 0), norm.pdf(norm.ppf(p))**2 / (p * (1 - p)))

    def test_empirical_solve_and_independent_calibration_contract(self):
        model = GaussianModel()
        lengths, coefficients, residual = model.interval_scores(3)
        streams = np.random.SeedSequence(1206).spawn(2)
        S_a, X_a = gaussian_sample(np.random.default_rng(streams[0]), 1800, lengths, coefficients, residual)
        threshold = math.sqrt(model.covariances()["variance"]) * norm.isf(0.2)
        G_a = X_a > threshold
        fit = EmpiricalGOCE(S_a, G_a, lengths, model.sigma_y).solve(0.08)
        self.assertTrue(fit["empirical_feasible"])
        alpha, z = np.asarray(fit["alpha"]), np.asarray(fit["z"])
        raw_energy = 0.5 * np.sum(alpha**2 * lengths) / model.sigma_y**2
        self.assertAlmostEqual(raw_energy, fit["J"], delta=1e-12)
        np.testing.assert_allclose(z, alpha * np.sqrt(lengths) / model.sigma_y)
        achieved_fitting_probability = np.mean(G_a * np.exp(S_a @ alpha / model.sigma_y - raw_energy))
        self.assertAlmostEqual(achieved_fitting_probability, G_a.mean() + 0.08, delta=1e-7)

        S_b, X_b = gaussian_sample(np.random.default_rng(streams[1]), 5000, lengths, coefficients, residual)
        G_b, score = X_b > threshold, S_b @ alpha / model.sigma_y
        calibrated, if_eta, if_rho = calibrate(score, G_b, fit["J"], 0.08)
        scale = calibrated["scale"]
        response = lambda amplitude: float(np.mean(G_b * np.expm1(amplitude * score - amplitude**2 * fit["J"])))
        self.assertAlmostEqual(response(scale), 0.08, delta=1e-11)
        epsilon = 1e-5
        slope = (response(scale + epsilon) - response(scale - epsilon)) / (2 * epsilon)
        self.assertAlmostEqual(slope, calibrated["derivative"], delta=1e-8)
        self.assertAlmostEqual(calibrated["rho"], calibrated["F"] * calibrated["eta"], delta=1e-12)
        self.assertAlmostEqual(float(if_eta.mean()), 0.0, delta=1e-10)
        self.assertAlmostEqual(float(if_rho.mean()), 0.0, delta=1e-10)
        self.assertEqual(if_eta.shape, (5000,))
        self.assertGreater(calibrated["eta_ci95"][0], 0.0)


class FiniteSampleCertificateTests(unittest.TestCase):
    def test_exact_binomial_coverage_including_boundary_probabilities(self):
        n, alpha = 12, 0.05
        intervals = [binomial_interval(k, n, alpha) for k in range(n + 1)]
        self.assertEqual(intervals[0][0], 0.0)
        self.assertEqual(intervals[-1][1], 1.0)
        for p in (0.0, 0.01, 0.05, 0.2, 0.5, 0.8, 0.99, 1.0):
            coverage = sum(binom.pmf(k, n, p) for k, (low, high) in enumerate(intervals)
                           if low <= p <= high)
            self.assertGreaterEqual(coverage, 1 - alpha - 1e-12)

    def test_rectangle_coverage_allows_dependent_pairs(self):
        n, alpha = 8, 0.05
        intervals = [binomial_interval(k, n, alpha / 2) for k in range(n + 1)]
        # Cell order: neither event, controlled only, baseline only, both.
        for probabilities in ([0.60, 0.20, 0.05, 0.15], [0.46, 0.34, 0.19, 0.01]):
            p, q = probabilities[2] + probabilities[3], probabilities[1] + probabilities[3]
            coverage = 0.0
            total = 0.0
            for n00 in range(n + 1):
                for n01 in range(n - n00 + 1):
                    for n10 in range(n - n00 - n01 + 1):
                        n11 = n - n00 - n01 - n10
                        probability = multinomial.pmf([n00, n01, n10, n11], n, probabilities)
                        total += probability
                        pl, pu = intervals[n10 + n11]
                        ql, qu = intervals[n01 + n11]
                        if pl <= p <= pu and ql <= q <= qu:
                            coverage += probability
            self.assertAlmostEqual(total, 1.0, delta=1e-12)
            self.assertGreaterEqual(coverage, 1 - alpha - 1e-12)

    def test_audit_uses_ordered_corner_and_requested_scaling_bound(self):
        n, p, q, delta = 3000, 0.2, 0.4, 0.1
        baseline = np.arange(n) < int(n * p)
        controlled = np.arange(n) < int(n * q)
        cost = 0.5 * (norm.ppf(q) - norm.ppf(p))**2 / 0.7
        test = audit_pair(baseline, controlled, cost, delta)
        pl, pu, ql, qu = test["marginal_rectangle"]
        self.assertEqual((pl, pu), binomial_interval(int(n * p), n, 0.05 / 2))
        self.assertEqual((ql, qu), binomial_interval(int(n * q), n, 0.05 / 2))
        for p_value in np.linspace(pl, pu, 5):
            for q_value in np.linspace(ql, qu, 5):
                self.assertGreaterEqual(d_bern(q_value, p_value) / cost + 1e-14,
                                        test["rho_lower_at_achieved_shift"])
                eta = 0.5 * (norm.ppf(q_value) - norm.ppf(p_value))**2 / cost
                self.assertGreaterEqual(eta + 1e-14, test["eta_lower_at_achieved_shift"])
        bound = requested_efficiency_bounds(test, cost, delta)
        self.assertTrue(bound["available"])
        for p_value in np.linspace(pl, pu, 7):
            self.assertGreaterEqual(d_bern(p_value + delta, p_value) / cost + 1e-14, bound["rho_lower"])
            eta = 0.5 * (norm.ppf(p_value + delta) - norm.ppf(p_value))**2 / cost
            self.assertGreaterEqual(eta + 1e-14, bound["eta_lower"])

    def test_overlap_and_nonmonotone_range_do_not_produce_requested_bounds(self):
        goal = np.arange(500) < 100
        test = audit_pair(goal, goal, 0.1, 0.1)
        self.assertEqual(test["eta_lower_at_achieved_shift"], 0.0)
        self.assertFalse(requested_efficiency_bounds(test, 0.1, 0.1)["available"])
        outside_range = dict(marginal_rectangle=[0.40, 0.45, 0.70, 0.75], rectangle_coverage=0.95)
        self.assertFalse(requested_efficiency_bounds(outside_range, 0.2, 0.1)["available"])


if __name__ == "__main__":
    unittest.main()
