#!/usr/bin/env python3
"""Independent deterministic checks for the revised GOCE manuscript.

This program checks analytic identities and generates a small comparison table.
It does NOT reproduce the nonlinear ensemble experiments in the original paper.
Requirements: Python 3.10+, NumPy, SciPy. Run from any working directory.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

try:
    from .paths import WORK_ROOT, STUDY_ROOT, REFERENCE_ROOT, input_path, output_path, output_directory, prepare_workdir, source_name
except ImportError:  # Direct script invocation.
    from paths import WORK_ROOT, STUDY_ROOT, REFERENCE_ROOT, input_path, output_path, output_directory, prepare_workdir, source_name


import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr, ndtri


def binary_kl(q: float, p: float) -> float:
    if not 0.0 < p < 1.0 or not 0.0 <= q <= 1.0:
        raise ValueError("Require 0 < p < 1 and 0 <= q <= 1.")
    if q == 0.0:
        return -math.log1p(-p)
    if q == 1.0:
        return -math.log(p)
    return q * (math.log(q) - math.log(p)) + (1.0 - q) * (
        math.log1p(-q) - math.log1p(-p)
    )


def normal_pdf(x: float) -> float:
    return math.exp(-0.5*x*x) / math.sqrt(2.0*math.pi)


def bound_factor(p: float, delta: float) -> float:
    q = p + delta
    if delta == 0.0:
        return normal_pdf(float(ndtri(p)))**2 / (p*(1-p))
    if not 0.0 < q < 1.0:
        raise ValueError("The finite-shift bound requires an interior target.")
    dz = float(ndtri(q) - ndtri(p))
    return 2.0*binary_kl(q,p)/(dz*dz)


def check_close(actual: float, expected: float, tolerance: float, name: str) -> None:
    if not math.isfinite(actual) or abs(actual-expected) > tolerance:
        raise AssertionError(f"{name}: {actual:.16g} vs {expected:.16g}; tolerance={tolerance}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=WORK_ROOT / "results_final")
    args = parser.parse_args()
    args.output_dir=output_directory(args.output_dir)
    result: dict[str, Any] = {"provenance": "Independent analytic checks; no nonlinear ensemble replication."}

    # The triangular linear system and the parameters stated in the manuscript.
    ax, ay, axy, sx, sy, T = -0.5, -0.8, 1.2, 0.7, 1.0, 5.0
    def kernel(t: float) -> float:
        return axy*(math.exp(ax*(T-t))-math.exp(ay*(T-t)))/(ax-ay)
    W = sy*sy*quad(lambda t: kernel(t)**2, 0.0, T, epsabs=1e-12)[0]
    Vx = sx*sx*quad(lambda t: math.exp(2*ax*(T-t)), 0.0, T, epsabs=1e-12)[0]
    V = W + Vx
    r = W/V
    check_close(W, 1.310459, 1e-5, "reported W")
    check_close(V, 1.797157, 1e-5, "reported variance")
    check_close(r, 0.729185, 1e-6, "reported linear GOCE")
    result["linear_gaussian"] = {"W": W, "variance": V, "variance_fraction": r}

    rows = []
    for p in (0.30, 0.05, 0.005):
        delta = p/2
        z = -float(ndtri(p))
        d = binary_kl(p+delta,p)
        B = r*normal_pdf(z)**2
        exact_rho = r*bound_factor(p,delta)
        local_rho = B/(p*(1-p))
        linearized_cost_rho = 2*B*d/delta**2
        joint = quad(lambda x: normal_pdf(x)*float(ndtr((r*x-z)/math.sqrt(1-r*r))),
                     z, np.inf, epsabs=1e-13, epsrel=1e-10)[0]
        sobol = (joint-p*p)/(p*(1-p))
        if not (0 <= local_rho <= sobol <= 1 and exact_rho <= bound_factor(p,delta)):
            raise AssertionError("Projection or indicator bound failed in linear benchmark.")
        rows.append({"p":p, "exact_rho":exact_rho, "local_rho":local_rho,
                     "linearized_cost_rho":linearized_cost_rho, "sobol":sobol,
                     "unrestricted_cost":d, "restricted_cost":d/exact_rho})
    result["indicator_comparison"] = rows

    # Exact Gaussian moment identity used in the uniform Hilbert-space remainder bound.
    nodes, weights = np.polynomial.hermite.hermgauss(100)
    nodes = math.sqrt(2)*nodes
    weights = weights/math.sqrt(math.pi)
    moment_checks = []
    for q in (0.01, 0.2, 1.0, 2.0):
        score = math.sqrt(q)*nodes
        density = np.exp(score-q/2)
        actual = float(np.dot(weights, (density-1-score)**2))
        expected = math.expm1(q)-q
        check_close(actual, expected, 2e-11*max(1,expected), "Gaussian remainder identity")
        moment_checks.append({"score_variance":q, "quadrature":actual, "formula":expected})
    result["remainder_identity"] = moment_checks

    # A nonlinear (two-sided) event with exactly zero first-order Gaussian score.
    max_violation = -math.inf
    for p in (0.01, 0.1, 0.5):
        z = -float(ndtri(p/2))
        for c in (0.05, 0.3, 0.8, 1.5):
            actual = float(ndtr(-z+c)+ndtr(-z-c))
            lower = float(ndtr(ndtri(p)-c))
            upper = float(ndtr(ndtri(p)+c))
            max_violation = max(max_violation, lower-actual, actual-upper)
            if actual < lower-1e-13 or actual > upper+1e-13:
                raise AssertionError("Universal Gaussian-testing bound failed.")
    z, c = 1.5, 1e-3
    p = float(2*ndtr(-z))
    actual_uplift = float(ndtr(-z+c)+ndtr(-z-c))-p
    second_order = z*normal_pdf(z)*c*c
    check_close(actual_uplift/second_order, 1.0, 1e-6, "symmetric-event second-order response")
    result["symmetric_event"] = {"maximum_bound_violation":max_violation,
                                   "second_order_response_ratio":actual_uplift/second_order}

    # Conditional entropy projection for a finite initial-state population.
    w = np.array([0.2,0.5,0.3]); p0=np.array([0.05,0.25,0.65]); beta=0.7
    p = float(w@p0)
    den = 1-p0+np.exp(beta)*p0
    q0 = np.exp(beta)*p0/den
    q = float(w@q0); delta=q-p
    cost = float(sum(wi*binary_kl(float(qi),float(pi)) for wi,qi,pi in zip(w,q0,p0)))
    K = float(w@np.log(den))-beta*p
    check_close(cost, beta*delta-K, 1e-13, "conditional entropy duality")
    if cost + 1e-13 < binary_kl(q,p):
        raise AssertionError("Initial-marginal cost ordering failed.")
    result["conditional_projection"]={"baseline":p,"target":q,"unrestricted_cost":binary_kl(q,p),
                                       "fixed_initial_cost":cost,"dual_cost":beta*delta-K}

    # The rare-event asymptotic is not expected to be accurate at moderate p.
    rare = []
    for lam in (0.5,-0.5,1.0):
        a=1+lam
        constant=4*(a*math.log(a)-lam)/math.log(a)**2
        for p in (1e-4,1e-12,1e-100):
            ratio=bound_factor(p,lam*p)/(constant*p*math.log(1/p))
            rare.append({"lambda":lam,"p":p,"exact_over_asymptotic":ratio})
        check_close(rare[-1]["exact_over_asymptotic"],1.0,0.03,"rare-event asymptotic")
    result["relative_rare_asymptotic"] = rare
    # A state-feedback perturbation that exceeds the deterministic bound.
    Tfb, kfb, zfb = 1.0, 0.01, 3.0
    v0 = Tfb**3/3.0
    vk = quad(lambda t: (math.expm1(kfb*(Tfb-t))/kfb)**2,
              0.0, Tfb, epsabs=1e-13)[0]
    pfb = float(ndtr(-zfb))
    qfb = float(ndtr(-zfb*math.sqrt(v0/vk)))
    jfb = (math.expm1(2*kfb*Tfb)-2*kfb*Tfb)/8
    feedback_ratio = binary_kl(qfb,pfb)/jfb
    deterministic_bound = bound_factor(pfb,qfb-pfb)
    if feedback_ratio <= deterministic_bound:
        raise AssertionError("Feedback counterexample did not exceed the deterministic bound.")
    result["feedback_counterexample"] = {
        "k":kfb,"z":zfb,"baseline_probability":pfb,"controlled_probability":qfb,
        "feasible_feedback_ratio":feedback_ratio,"deterministic_bound":deterministic_bound,
        "cost":jfb,
    }
    result["ess_gate_cost"] = -0.5*math.log(0.3)
    result["status"] = "all deterministic checks passed"

    (args.output_dir/"analytic_checks.json").write_text(json.dumps(result,indent=2)+"\n")
    table = r'''% Generated by validate_analytic.py; no Monte Carlo data.
\begin{table}[H]
\centering
\caption{Independent analytic comparison in the linear--Gaussian benchmark.
The finite target is $\Delta=p/2$. The local limit and the linearized-cost
prediction are different quantities: the latter retains the exact Bernoulli
numerator but approximates the constrained cost.}
\label{tab:analytic-local}
\small
\begin{tabular}{rcccc}
\toprule
$p$ & exact $\rho$ & local $\rho(0^+)$ & $I/I_{\rm lin}$ & $S_y$ \\
\midrule
'''
    for row in rows:
        table += (f"{row['p']:.3f} & {row['exact_rho']:.6f} & {row['local_rho']:.6f} & "
                  f"{row['linearized_cost_rho']:.6f} & {row['sobol']:.6f} "+r"\\"+"\n")
    table += r"\bottomrule"+"\n"+r"\end{tabular}"+"\n"+r"\end{table}"+"\n"
    (args.output_dir/"analytic_comparison.tex").write_text(table)
    print(json.dumps({"status":result["status"],"linear_gaussian":result["linear_gaussian"],
                      "indicator_comparison":rows},indent=2))

if __name__ == "__main__":
    main()
