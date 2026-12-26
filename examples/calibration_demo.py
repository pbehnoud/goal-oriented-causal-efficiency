"""A small synthetic fit/calibrate/test example using the active GOCE routines.

Run from the repository root:
    python examples/calibration_demo.py --output-dir work/examples

The terminal output and Brownian interval scores are sampled from their exact
joint Gaussian law. Full SDE trajectories are not simulated. This educational
example uses smaller samples than the paper and never replaces its results.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from math import sqrt
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy.stats import norm

from examples._common import output_directory, write_json
from examples.gaussian_costs import GaussianModel, bernoulli_kl
from experiments.low_dimensional.code.goce_estimator import EmpiricalGOCE
from experiments.low_dimensional.code.ray_inference import audit_pair, calibrate


def gaussian_sample(rng: np.random.Generator, paths: int, lengths: np.ndarray,
                    coefficients: np.ndarray, residual_variance: float) -> tuple[np.ndarray, np.ndarray]:
    """Return stored Wiener increments S and the matching terminal output X."""
    if paths < 2:
        raise ValueError("At least two paths are needed for variance estimates.")
    standardized_scores = rng.standard_normal((paths, len(lengths)))
    output = standardized_scores @ coefficients
    output += sqrt(residual_variance) * rng.standard_normal(paths)
    increments = standardized_scores * np.sqrt(lengths)
    return increments, output


def requested_efficiency_bounds(test: dict, cost: float, delta: float) -> dict:
    """Requested-shift bounds in the paper's monotone baseline-probability range.

    When p_U + delta < 1/2, both requested-shift cost numerators decrease
    with the baseline probability. Their infima are therefore at p_U. Outside
    this range the demonstration reports no bound rather than treating a
    numerical minimizer as a certified infimum.
    """
    if not np.isfinite(cost) or cost <= 0 or not np.isfinite(delta) or delta <= 0:
        raise ValueError("Positive finite cost and request required.")
    _, p_upper, q_lower, _ = test["marginal_rectangle"]
    result = dict(available=False, confidence=float(test["rectangle_coverage"]),
                  eta_lower=None, rho_lower=None)
    if not (0 < p_upper < q_lower < 1) or q_lower - p_upper < delta:
        return dict(result, reason="The independent rectangle did not establish delivery of the request.")
    if p_upper + delta >= 0.5:
        return dict(result, reason="The baseline interval is outside this example's monotone range.")
    quantile_gap = float(norm.ppf(p_upper + delta) - norm.ppf(p_upper))
    return dict(result, available=True, eta_lower=0.5 * quantile_gap**2 / cost,
                rho_lower=bernoulli_kl(p_upper + delta, p_upper) / cost,
                reason="The rectangle establishes delivery; continuity supplies an exactly feasible scaled control.")


def run_demo(*, seed: int = 20261226, fit_paths: int = 6000,
             calibration_paths: int = 20000, test_pairs: int = 40000,
             certificate_pairs: int = 40000, basis_intervals: int = 6) -> dict:
    """Run four independent sample roles without reading or writing data files."""
    if min(fit_paths, calibration_paths, test_pairs, certificate_pairs) < 2:
        raise ValueError("Every sample must contain at least two independent draws.")
    model = GaussianModel()
    covariance = model.covariances()
    lengths, coefficients, residual_variance = model.interval_scores(basis_intervals)
    variance = covariance["variance"]
    reference_probability, delta, margin_multiplier = 0.20, 0.10, 1.5
    threshold = float(sqrt(variance) * norm.isf(reference_probability))

    # Spawn once, before drawing any data. Every role gets its own child stream.
    sequences = np.random.SeedSequence(seed).spawn(4)
    generators = [np.random.default_rng(sequence) for sequence in sequences]
    sizes = [fit_paths, calibration_paths, test_pairs, certificate_pairs]
    purposes = [
        "A: fit a control direction for the fixed terminal event and request",
        "B: independently calibrate the requested and prespecified margin amplitudes",
        "C: test the frozen requested-amplitude control",
        "D: test the frozen margin-amplitude control for a requested-shift certificate",
    ]
    sample_roles = {
        role: dict(count=count, root_seed=seed, spawn_key=list(sequence.spawn_key), purpose=purpose)
        for role, count, sequence, purpose in zip("ABCD", sizes, sequences, purposes)
    }

    increments_a, output_a = gaussian_sample(
        generators[0], fit_paths, lengths, coefficients, residual_variance
    )
    goal_a = output_a > threshold
    estimator = EmpiricalGOCE(increments_a, goal_a, lengths, model.sigma_y)
    fit = estimator.solve(delta)
    if not fit["empirical_feasible"]:
        raise RuntimeError(f"The small fitting example did not find an accepted solution: {fit}")
    direction_z = np.asarray(fit["z"])
    direction_alpha = np.asarray(fit["alpha"])
    direction_cost = float(fit["J"])

    increments_b, output_b = gaussian_sample(
        generators[1], calibration_paths, lengths, coefficients, residual_variance
    )
    goal_b = output_b > threshold
    score_b = increments_b @ direction_alpha / model.sigma_y
    requested_calibration, _, _ = calibrate(score_b, goal_b, direction_cost, delta)
    margin_calibration, _, _ = calibrate(
        score_b, goal_b, direction_cost, margin_multiplier * delta
    )

    # Both amplitudes are now frozen. Neither C nor D changes the control.
    response_per_amplitude = float(coefficients @ direction_z)
    requested_displacement = requested_calibration["scale"] * response_per_amplitude
    margin_displacement = margin_calibration["scale"] * response_per_amplitude

    _, output_c = gaussian_sample(
        generators[2], test_pairs, lengths, coefficients, residual_variance
    )
    requested_test = audit_pair(
        output_c > threshold, output_c + requested_displacement > threshold,
        requested_calibration["J"], delta,
    )

    _, output_d = gaussian_sample(
        generators[3], certificate_pairs, lengths, coefficients, residual_variance
    )
    margin_test = audit_pair(
        output_d > threshold, output_d + margin_displacement > threshold,
        margin_calibration["J"], delta,
    )
    certificate = requested_efficiency_bounds(margin_test, margin_calibration["J"], delta)

    # These oracle values are available only because this example is Gaussian.
    direction_norm_squared = float(direction_z @ direction_z)
    oracle = dict(
        finite_basis_optimal_eta=float(coefficients @ coefficients) / variance,
        fitted_direction_population_eta=response_per_amplitude**2 / (variance * direction_norm_squared),
        requested_control_true_uplift=float(
            norm.sf((threshold - requested_displacement) / sqrt(variance)) - reference_probability
        ),
        margin_control_true_uplift=float(
            norm.sf((threshold - margin_displacement) / sqrt(variance)) - reference_probability
        ),
    )
    return dict(
        kind="educational_synthetic_demonstration_not_paper_results",
        sampling="Exact joint Gaussian law of terminal x(T) and stored Wiener interval increments; no full paths are stored.",
        model=asdict(model), covariances=covariance,
        target=dict(reference_probability_known=reference_probability, threshold=threshold,
                    requested_delta=delta, calibration_margin_multiplier=margin_multiplier),
        sample_roles=sample_roles,
        basis=dict(intervals=basis_intervals, interval_lengths=lengths.tolist(),
                   score_output_covariances=coefficients.tolist()),
        fit=fit, calibration_requested=requested_calibration,
        calibration_margin=margin_calibration, test_requested=requested_test,
        test_margin=margin_test, requested_shift_certificate=certificate, oracle=oracle,
        notes=[
            "The full finite-basis fit is the best accepted empirical solution found, not a global-optimality certificate.",
            "Calibration intervals are asymptotic and condition on the fitted direction, goal, and fixed request.",
            "Each test rectangle has individual 95% coverage; the two reported rectangles are not a joint 95% claim.",
            "Achieved-shift lower bounds apply at the control's population-achieved shift.",
            "The D certificate bounds optimal efficiency at the original request via a feasible scaled control; it does not identify that scaling.",
            "Oracle quantities are teaching checks available from this exact Gaussian model, not inputs to fitting or calibration.",
        ],
    )


def save_plot(path: Path, results: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    requested, margin = results["test_requested"], results["test_margin"]
    values = np.array([requested["uplift_fraction"], margin["uplift_fraction"]])
    intervals = np.array([requested["uplift_fraction_ci95"], margin["uplift_fraction_ci95"]])
    error = np.vstack((values - intervals[:, 0], intervals[:, 1] - values))
    figure, axis = plt.subplots(figsize=(7.0, 4.5))
    figure.subplots_adjust(left=0.12, right=0.98, top=0.89, bottom=0.25)
    axis.errorbar([0, 1], values, yerr=error, fmt="o", capsize=5, color="tab:blue")
    axis.axhline(1, color="black", linewidth=1, label="Original request")
    axis.axhline(1.5, color="tab:orange", linestyle="--", linewidth=1, label="Planned margin")
    axis.set(xticks=[0, 1], xticklabels=["C: requested amplitude", "D: margin amplitude"],
             ylabel="Measured uplift / original request",
             xlim=(-0.5, 1.5), ylim=(min(0.9, float(intervals.min()) - 0.03),
                                    max(1.6, float(intervals.max()) + 0.03)))
    axis.set_title("Synthetic Gaussian demonstration: independent tests", fontsize=12)
    figure.text(0.12, 0.045, "Bars: paired 95% asymptotic intervals for frozen controls.\n"
                "Finite-sample efficiency bounds are recorded separately in JSON.", fontsize=8)
    axis.legend(frameon=True, framealpha=1, fontsize=8, loc="upper left")
    axis.grid(axis="y", alpha=0.2)
    figure.savefig(path, dpi=170)
    plt.close(figure)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="Output directory; default: GOCE_WORKDIR/examples or work/examples.")
    parser.add_argument("--seed", type=int, default=20261226)
    parser.add_argument("--fit-paths", type=int, default=6000)
    parser.add_argument("--calibration-paths", type=int, default=20000)
    parser.add_argument("--test-pairs", type=int, default=40000)
    parser.add_argument("--certificate-pairs", type=int, default=40000)
    parser.add_argument("--basis-intervals", type=int, default=6)
    parser.add_argument("--no-plot", action="store_true", help="Write only the JSON report.")
    args = parser.parse_args(argv)
    destination = output_directory(args.output_dir)
    results = run_demo(seed=args.seed, fit_paths=args.fit_paths,
                       calibration_paths=args.calibration_paths, test_pairs=args.test_pairs,
                       certificate_pairs=args.certificate_pairs, basis_intervals=args.basis_intervals)
    write_json(destination / "calibration_demo.json", results)
    if not args.no_plot:
        save_plot(destination / "calibration_demo.png", results)
    print("Educational synthetic Gaussian demonstration; these are not paper results.")
    print("A fits; B calibrates; C tests the request; D tests a planned margin.")
    print(f"Calibrated direction eta estimate: {results['calibration_requested']['eta']:.4f}")
    print(f"Known population eta for that direction: {results['oracle']['fitted_direction_population_eta']:.4f}")
    print(f"C uplift / request: {results['test_requested']['uplift_fraction']:.3f}")
    print(f"D uplift / request: {results['test_margin']['uplift_fraction']:.3f}")
    certificate = results["requested_shift_certificate"]
    if certificate["available"]:
        print("D requested-shift individual 95% lower confidence bounds: "
              f"eta >= {certificate['eta_lower']:.4f}, rho >= {certificate['rho_lower']:.4f}")
    else:
        print(f"No requested-shift efficiency certificate: {certificate['reason']}")
    print("The empirical fit does not certify a globally optimal intervention.")
    print(f"Saved outputs to {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
