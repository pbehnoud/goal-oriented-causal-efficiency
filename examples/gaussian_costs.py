"""Compute the paper's scalar linear--Gaussian benchmark by quadrature.

Run from the repository root:
    python examples/gaussian_costs.py --output-dir work/examples

This is a deterministic calculation, with no Monte Carlo simulation. The
quadrature computes the continuous-time model, including the full forcing
kernel after an intervention window ends.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
from math import exp, inf, isfinite, sqrt
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy.integrate import quad
from scipy.special import exprel, xlogy
from scipy.stats import norm

from examples._common import output_directory, write_json


@dataclass(frozen=True)
class GaussianModel:
    """dx=(a_x*x+coupling*y)dt+sigma_x*dW_x; dy=a_y*y*dt+sigma_y*dW_y.

    Both initial states are zero. A deterministic raw control is added to the
    y drift on [0, window]; None selects the full [0, horizon] window.
    """

    a_x: float = -0.5
    a_y: float = -0.8
    coupling: float = 1.2
    sigma_x: float = 0.7
    sigma_y: float = 1.0
    horizon: float = 5.0
    window: float | None = None

    def __post_init__(self) -> None:
        values = (self.a_x, self.a_y, self.coupling, self.sigma_x,
                  self.sigma_y, self.horizon, self.control_window)
        if not all(isfinite(value) for value in values):
            raise ValueError("Model parameters must be finite.")
        if self.horizon <= 0 or not 0 <= self.control_window <= self.horizon:
            raise ValueError("Require 0 <= window <= horizon and horizon > 0.")
        if self.sigma_x < 0 or self.sigma_y <= 0:
            raise ValueError("Require sigma_x >= 0 and sigma_y > 0.")

    @property
    def control_window(self) -> float:
        return self.horizon if self.window is None else self.window

    def kernel(self, time: float) -> float:
        """Mean response of x(T) to one unit of forcing at the given time."""
        lag = self.horizon - time
        # exprel handles a_x == a_y and small rate differences without cancellation.
        return float(self.coupling * exp(self.a_x * lag) * lag
                     * exprel((self.a_y - self.a_x) * lag))

    def covariances(self) -> dict[str, float]:
        """Return forcing-window variance W and the full terminal variance."""
        options = dict(epsabs=1e-12, epsrel=1e-12)
        forcing = self.sigma_y**2 * quad(
            lambda time: self.kernel(time)**2, 0, self.control_window, **options
        )[0]
        from_y = self.sigma_y**2 * quad(
            lambda time: self.kernel(time)**2, 0, self.horizon, **options
        )[0]
        from_x = self.sigma_x**2 * quad(
            lambda time: exp(2 * self.a_x * (self.horizon - time)),
            0, self.horizon, **options
        )[0]
        variance = from_x + from_y
        if variance <= 0:
            raise ValueError("The terminal goal must have positive variance.")
        return dict(W=float(forcing), variance=float(variance),
                    variance_from_x=float(from_x), variance_from_y=float(from_y),
                    linear_efficiency=float(forcing / variance))

    def interval_scores(self, intervals: int) -> tuple[np.ndarray, np.ndarray, float]:
        """Covariances of x(T) with standardized Brownian interval increments.

        If t_k are independent N(0,1), then
        x(T) = sum_k b_k*t_k + sqrt(residual_variance)*epsilon
        has the exact joint Gaussian law of the terminal output and stored
        scores. This does not generate or claim to store full trajectories.
        """
        if intervals < 1 or self.control_window <= 0:
            raise ValueError("Require a positive number of intervals and a nonzero window.")
        edges = np.linspace(0.0, self.control_window, intervals + 1)
        lengths = np.diff(edges)
        coefficients = np.array([
            self.sigma_y * quad(self.kernel, left, right, epsabs=1e-12)[0] / sqrt(length)
            for left, right, length in zip(edges[:-1], edges[1:], lengths)
        ])
        variance = self.covariances()["variance"]
        residual = variance - float(coefficients @ coefficients)
        if residual < -1e-12 * variance:
            raise ArithmeticError("Negative conditional variance in Gaussian sampling.")
        return lengths, coefficients, max(0.0, residual)


def bernoulli_kl(q: float, p: float) -> float:
    """KL(Ber(q) || Ber(p)); the example uses an interior reference p."""
    if not (0 < p < 1 and 0 <= q <= 1):
        raise ValueError("Require 0 < p < 1 and 0 <= q <= 1.")
    return float(xlogy(q, q / p) + xlogy(1 - q, (1 - q) / (1 - p)))


def mean_shift_costs(delta: float, variance: float, W: float) -> dict[str, float]:
    """Exact unrestricted and deterministic costs for the linear goal x(T)."""
    if not isfinite(delta) or delta == 0 or variance <= 0 or W < 0:
        raise ValueError("Require a finite nonzero shift, positive variance, and W >= 0.")
    unrestricted = delta**2 / (2 * variance)
    restricted = delta**2 / (2 * W) if W else inf
    return dict(delta=delta, I=unrestricted, J_opt=restricted,
                rho=unrestricted / restricted)


def indicator_costs(p: float, delta: float, variance: float, W: float) -> dict[str, float]:
    """Exact costs for a terminal threshold with probabilities p and p+delta."""
    q = p + delta
    if not (0 < p < 1 and 0 < q < 1) or delta == 0 or variance <= 0 or W < 0:
        raise ValueError("Require distinct interior probabilities, positive variance, and W >= 0.")
    gap = float(norm.ppf(q) - norm.ppf(p))
    deterministic = 0.5 * gap**2
    unrestricted = bernoulli_kl(q, p)
    restricted = variance * deterministic / W if W else inf
    return dict(p=p, delta=delta, q=q, threshold=float(sqrt(variance) * norm.isf(p)),
                mean_displacement=sqrt(variance) * gap,
                I=unrestricted, C_det=deterministic, J_opt=restricted,
                F=unrestricted / deterministic, rho=unrestricted / restricted,
                eta=deterministic / restricted)


def indicator_sobol(p: float, correlation: float) -> float:
    """First-order Sobol index from the shared-window Gaussian copy identity."""
    if not (0 < p < 1 and 0 <= correlation <= 1):
        raise ValueError("Require an interior probability and correlation in [0, 1].")
    if correlation == 0:
        return 0.0
    if correlation == 1:
        return 1.0
    threshold = float(norm.isf(p))
    joint = quad(
        lambda value: norm.pdf(value) * norm.sf(
            (threshold - correlation * value) / sqrt(1 - correlation**2)
        ), threshold, np.inf, epsabs=1e-12, epsrel=1e-10
    )[0]
    return float((joint - p**2) / (p * (1 - p)))


def build_results(model: GaussianModel | None = None) -> dict:
    model = GaussianModel() if model is None else model
    covariance = model.covariances()
    variance, W = covariance["variance"], covariance["W"]
    linear = [mean_shift_costs(delta, variance, W) for delta in (-1.0, 0.5, 1.0)]
    indicators = []
    for p in (0.30, 0.05, 0.005):
        row = indicator_costs(p, p / 2, variance, W)
        row["indicator_sobol"] = indicator_sobol(p, W / variance)
        indicators.append(row)
    return dict(kind="deterministic_analytic_example", model=asdict(model),
                covariances=covariance, linear_goals=linear, indicator_goals=indicators,
                interpretation={
                    "I": "Unrestricted minimum KL cost in nats.",
                    "J_opt": "Exact minimum deterministic forcing cost for this Gaussian model.",
                    "C_det": "Universal deterministic indicator benchmark cost.",
                    "rho": "I / J_opt; the original GOCE.",
                    "eta": "C_det / J_opt; constant W / Var(x(T)) for these thresholds.",
                })


def save_plot(path: Path, results: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    covariance = results["covariances"]
    variance, W = covariance["variance"], covariance["W"]
    shifts = np.linspace(-1.0, 1.0, 201)
    probabilities = np.geomspace(0.001, 0.4, 100)
    rows = [indicator_costs(p, p / 2, variance, W) for p in probabilities]
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.9), constrained_layout=True)
    axes[0].plot(shifts, shifts**2 / (2 * variance), label="Unrestricted cost I")
    axes[0].plot(shifts, shifts**2 / (2 * W), label="Optimal forcing cost J")
    axes[0].set(xlabel="Requested mean shift", ylabel="Information cost (nats)",
                title=f"Linear goal: GOCE = {W / variance:.3f}")
    axes[1].semilogx(probabilities, [row["rho"] for row in rows], label="GOCE rho")
    axes[1].semilogx(probabilities, [row["F"] for row in rows], "--", label="Universal factor F")
    axes[1].axhline(W / variance, color="tab:green", label="Efficiency eta")
    axes[1].set(xlabel="Reference event probability p", ylabel="Efficiency / factor",
                ylim=(0, 1), title="Threshold goals: requested increase = p / 2")
    for axis in axes:
        axis.grid(alpha=0.2)
        axis.legend(frameon=False, fontsize=8)
    figure.savefig(path, dpi=170)
    plt.close(figure)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="Output directory; default: GOCE_WORKDIR/examples or work/examples.")
    parser.add_argument("--no-plot", action="store_true", help="Write only JSON and CSV.")
    args = parser.parse_args(argv)
    destination = output_directory(args.output_dir)
    results = build_results()
    write_json(destination / "gaussian_costs.json", results)
    with (destination / "gaussian_indicator_costs.csv").open("w", newline="", encoding="utf-8") as stream:
        rows = results["indicator_goals"]
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if not args.no_plot:
        save_plot(destination / "gaussian_costs.png", results)
    covariance = results["covariances"]
    print("Deterministic analytic calculation for the paper's scalar Gaussian model")
    print(f"W = {covariance['W']:.10f}")
    print(f"Var(x(T)) = {covariance['variance']:.10f}")
    print(f"Linear GOCE = {covariance['linear_efficiency']:.10f}")
    print("\nIndicator goal      I        C_det      J_opt      rho       eta")
    for row in results["indicator_goals"]:
        print(f"p={row['p']:<7.3g}  {row['I']:.6f}  {row['C_det']:.6f}  "
              f"{row['J_opt']:.6f}  {row['rho']:.6f}  {row['eta']:.6f}")
    print(f"\nSaved outputs to {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
