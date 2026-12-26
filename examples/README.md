# Quick examples

Run these commands from the repository root after installing its requirements.
Both examples write to `work/examples` by default. Set `GOCE_WORKDIR` to change
the work-directory base, or pass `--output-dir /your/output/directory` directly.
The scripts reject output paths inside the repository's shipped `reference`
folders. Add `--no-plot` to produce the numerical files only.

## 1. Calculate the costs in the Gaussian model

```bash
python examples/gaussian_costs.py
```

This deterministic example uses the paper's model, with zero initial state and
forcing throughout `[0,5]`:

```text
dx = (-0.5 x + 1.2 y) ds + 0.7 dW_x
dy = -0.8 y ds + dW_y
```

Quadrature of the response kernel gives:

| Quantity | Value |
|---|---:|
| Forcing-window variance `W` | 1.3104613403 |
| Terminal variance `Var(x(T))` | 1.7971597463 |
| Linear-goal GOCE `W / Var(x(T))` | 0.7291846721 |

For a mean shift `Delta`, the unrestricted cost is
`I = Delta**2 / (2 Var(x(T)))`, while the minimum forcing cost is
`J_opt = Delta**2 / (2 W)`. Their ratio is GOCE.

For a terminal threshold, `I` becomes the Bernoulli relative entropy and
`C_det` is half the squared difference of the two standard-normal quantiles.
The script computes `I`, `C_det`, `J_opt`, `rho = I/J_opt`, and
`eta = C_det/J_opt`. At probabilities `0.30`, `0.05`, and `0.005`, each with
`Delta = p/2`, GOCE is approximately `0.457`, `0.199`, and `0.039`.
Here `eta` remains `0.729`: the changing factor is `F = I/C_det`.

Outputs:

- `gaussian_costs.json`: model settings, variance decomposition, costs for
  linear and indicator goals, and indicator Sobol comparisons.
- `gaussian_indicator_costs.csv`: the three indicator comparisons.
- `gaussian_costs.png`: cost curves and the factorization `rho = F eta`.

## 2. Fit, calibrate, and test on separate samples

```bash
python examples/calibration_demo.py
```

This is an **educational synthetic demonstration, not a reproduction of the
paper's numerical results**. It calls the active `EmpiricalGOCE`, `calibrate`,
and `audit_pair` routines from `experiments/low_dimensional/code`.

The example samples the exact joint Gaussian distribution of the terminal
output and stored Brownian interval increments. It does not generate full
trajectories. The control is constant on each of six time intervals.
The terminal event has known reference probability `p=0.20`, and the requested
probability increase is `Delta=0.10`.

| Sample | Default size | Role |
|---|---:|---|
| A | 6,000 | Fit a direction using the empirical constrained solver. |
| B | 20,000 | Calibrate its amplitude to the request and, separately, to a prespecified `1.5 Delta` margin. |
| C | 40,000 pairs | Test the frozen control calibrated to the request. |
| D | 40,000 pairs | Test the frozen margin control and attempt a certificate at the original request. |

Four child generators from one `SeedSequence` separate these roles. Within a
test pair, baseline and controlled outputs share the same Gaussian draw.
Neither test sample selects or recalibrates a control. The JSON records the
root seed, child spawn keys, sample sizes, fitted coefficients, calibration
intervals, independent tests, and exact Gaussian values available for comparison.

The empirical solver reports its best accepted fit; it does not prove global
optimality. Calibration intervals are asymptotic and conditional on that fit.
The binomial-rectangle bounds have individual finite-sample 95% coverage.
The C and D rectangles are not presented as a joint 95% guarantee.

A D certificate requires its conservative uplift bound to reach the original
request. Continuity then supplies a scaled feasible control at no greater cost.
The example evaluates the requested-shift efficiency bounds only when
`p_upper + Delta < 1/2`, where the numerator minimum is known analytically.
Otherwise, it reports that no requested-shift efficiency bound was evaluated.
A failure to certify does not establish absence of an effect.

Outputs are `calibration_demo.json` and `calibration_demo.png`. Use `--help` to
change the sample sizes, basis size, root seed, or output destination. Small
samples can fail to fit or calibrate, or give no certificate; the scripts do
not adjust a control after observing its test results.

## Tests

```bash
python -m unittest discover -s tests -v
```

The tests check the analytic kernel and costs, threshold delivery, window and
basis restrictions, estimator/calibration interfaces, exact binomial coverage,
rectangle coverage with dependent pairs, conservative bound directions, and
the documented command-line outputs. Coverage checks enumerate small finite
sample spaces rather than rerunning the paper's coverage simulations.

The examples require NumPy and SciPy; plots additionally use Matplotlib. The
test runner is Python's standard-library `unittest`. Numba is not needed for
these two examples, although the full experiment simulators use it.
