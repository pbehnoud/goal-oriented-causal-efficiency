"""Deterministic checks against the Gaussian identities used in the paper."""
import math
import unittest

import numpy as np
from scipy.integrate import quad
from scipy.stats import norm

from examples.gaussian_costs import (
    GaussianModel, indicator_costs, indicator_sobol, mean_shift_costs,
)


class GaussianCostTests(unittest.TestCase):
    def setUp(self):
        self.model = GaussianModel()
        self.covariance = self.model.covariances()

    def test_paper_constants_from_quadrature(self):
        self.assertAlmostEqual(self.covariance["W"], 1.3104613403, delta=1e-9)
        self.assertAlmostEqual(self.covariance["variance"], 1.7971597463, delta=1e-9)
        self.assertAlmostEqual(self.covariance["linear_efficiency"], 0.7291846721, delta=1e-9)

    def test_kernel_matches_variation_of_constants_including_equal_rates(self):
        for model in (self.model, GaussianModel(a_y=-0.5)):
            for time in (0.0, 1.25, 4.9, 5.0):
                integrated = quad(
                    lambda s: model.coupling * math.exp(model.a_x * (model.horizon - s))
                    * math.exp(model.a_y * (s - time)), time, model.horizon
                )[0]
                self.assertAlmostEqual(model.kernel(time), integrated, delta=1e-12)

    def test_minimum_energy_control_delivers_both_signs(self):
        W, variance = self.covariance["W"], self.covariance["variance"]
        for delta in (-0.4, 0.4):
            control = lambda s: delta * self.model.sigma_y**2 * self.model.kernel(s) / W
            delivered = quad(lambda s: self.model.kernel(s) * control(s), 0, 5)[0]
            energy = quad(lambda s: control(s)**2 / self.model.sigma_y**2, 0, 5)[0] / 2
            costs = mean_shift_costs(delta, variance, W)
            self.assertAlmostEqual(delivered, delta, delta=1e-12)
            self.assertAlmostEqual(energy, costs["J_opt"], delta=1e-12)
            self.assertAlmostEqual(costs["I"] / energy, W / variance, delta=1e-12)

    def test_indicator_constraint_and_factorization(self):
        W, variance = self.covariance["W"], self.covariance["variance"]
        for p in (0.30, 0.05, 0.005):
            for delta in (p / 2, -p / 3):
                row = indicator_costs(p, delta, variance, W)
                delivered_probability = norm.sf(
                    (row["threshold"] - row["mean_displacement"]) / math.sqrt(variance)
                )
                self.assertAlmostEqual(delivered_probability, p + delta, delta=1e-13)
                self.assertLess(row["I"], row["C_det"])
                self.assertLessEqual(row["C_det"], row["J_opt"])
                self.assertAlmostEqual(row["rho"], row["F"] * row["eta"], delta=1e-13)
                self.assertAlmostEqual(row["eta"], W / variance, delta=1e-13)

    def test_window_and_basis_restrictions_increase_cost(self):
        shorter = GaussianModel(window=2.5).covariances()
        self.assertEqual(shorter["variance"], self.covariance["variance"])
        self.assertLess(shorter["W"], self.covariance["W"])
        self.assertGreater(mean_shift_costs(0.5, shorter["variance"], shorter["W"])["J_opt"],
                           mean_shift_costs(0.5, self.covariance["variance"], self.covariance["W"])["J_opt"])
        _, coarse, _ = self.model.interval_scores(4)
        _, fine, _ = self.model.interval_scores(8)
        self.assertLessEqual(float(coarse @ coarse), float(fine @ fine))
        self.assertLessEqual(float(fine @ fine), self.covariance["W"] + 1e-12)
        unreachable = mean_shift_costs(0.5, self.covariance["variance"], 0.0)
        self.assertTrue(math.isinf(unreachable["J_opt"]))
        self.assertEqual(unreachable["rho"], 0.0)

    def test_sobol_special_cases_and_reported_values(self):
        self.assertEqual(indicator_sobol(0.2, 0.0), 0.0)
        self.assertEqual(indicator_sobol(0.2, 1.0), 1.0)
        correlation = self.covariance["linear_efficiency"]
        for p, reported in ((0.30, 0.506), (0.05, 0.389), (0.005, 0.252)):
            self.assertAlmostEqual(indicator_sobol(p, correlation), reported, delta=0.0006)


if __name__ == "__main__":
    unittest.main()
