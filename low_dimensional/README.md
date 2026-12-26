# Gaussian and low-dimensional experiments

This directory contains the Gaussian calculation and the dyad, topographic,
and SPEKF-type experiments used in the paper. It includes the active numerical
code, the recorded results, and the scripts that turn those results into tables
and figures. The Lorenz–96 study is in `../lorenz96/`.

## Rebuild the figures and tables without running experiments

From the repository root, after installing `requirements.txt`, run:

```bash
python experiments/low_dimensional/code/reproduce_assets.py --source reference
python experiments/low_dimensional/code/verify_reference.py
```

The first command reads only the shipped recorded results. It creates 18 LaTeX
tables and eight statistical figures, and copies the two published illustrative
figures. No paths, fitted controls, calibration roots, or bootstrap samples are
generated. The main endpoint table includes both estimated efficiencies,
`eta_d` and `rho_d`, at the common and rare settings. Its `rho_d` entries are
computed from the full-precision calibration probability, request, and cost.
The second command checks all reference-file hashes and recomputes the saved
costs, efficiency identities, delivery diagnostics, and six requested-shift
certificates.

Outputs go to `work/low_dimensional/` under the repository root. Set a shared
base directory to choose another location:

```bash
export GOCE_WORKDIR=/absolute/path/to/goce-work
python experiments/low_dimensional/code/reproduce_assets.py --source reference
```

The study then writes to `/absolute/path/to/goce-work/low_dimensional/`.
The script path can be absolute, so these commands also work from another
current directory. NumPy, SciPy, Numba, and Matplotlib are the only third-party
requirements for this subtree. The asset command does not use PyMuPDF, LaTeX,
or an external PDF editor. Matplotlib embeds TrueType fonts. The scientific
values are reproduced from the recorded results; PDF metadata and rendering
can vary with the local plotting environment. The two copied illustration
PDFs are byte-identical to the published assets.

## Files and statistical roles

| Location | Contents |
|---|---|
| `code/` | Active simulators, fitting and calibration routines, experiment drivers, arithmetic checks, and asset generation. |
| `reference/results/` | Fitting records, matched-target direction comparisons, and the recorded numerical environment and implementation-check log. |
| `reference/results_final/` | Independent calibration/test records, repetitions, requested-shift certificates, quantile and initial-state diagnostics, and grid/solver checks. |
| `reference/illustrations/` | The two published illustrative trajectory PDFs. |
| `legacy_parity/` | Three original simulators used by the equation/noise-ordering check, plus the documented historical four-start estimator. |
| `illustrations/` | Optional generators for the two illustrative trajectory figures. |
| `RESULTS_MANIFEST.json` | Exact mapping from paper claims and assets to recorded files, fields, and generating drivers. |
| `PROVENANCE.json` | Source-to-package mapping and hashes, including the portability edits. |
| `reference/SHA256SUMS.txt` | Hashes of the 22 immutable recorded files and illustration PDFs. |

The `*_independent_validation.json` files contain the original fitting results
and an earlier validation/refinement ensemble. Their `direct` entries are not
the final three-sample experiment's C results. Final calibration and direct
tests are in `*_three_split_0.json`. The topographic files ending in `_1` and
`_2` repeat B and C while holding the original A-fitted goals and directions
fixed. They are not independent refits.

Calibration intervals are conditional asymptotic intervals for a fixed fitted
goal and direction. Direct-test response intervals condition on the frozen
A/B-selected control. The binomial-rectangle bounds have a different role:
they certify efficiencies at the achieved shift, or at the request when the
stated delivery condition holds. `certified_targets.json` records the separate
six-control experiment with a prespecified 1.5-times-request calibration margin
and untouched D sample. All simulation certificates concern the specified
Euler models. None certifies a global empirical optimum or continuous-time
discretization error.

## Input selection and output protection

Numerical drivers that consume fitted results use `GOCE_INPUTS=work` by default.
To use the original frozen fitting controls explicitly, set
`GOCE_INPUTS=reference`. These are the only choices. There is no automatic
fallback when a generated file is missing, so a partial fresh run cannot
silently acquire archived controls. The asset command separately requires
`--source reference` or `--source work` and checks that its selected result set
is complete before generating assets.

All generated results, caches, and plots go to the work directory. Output
helpers reject paths inside this study's `reference/` directory. Python import
may initialize a work-directory Numba cache; it does not start an experiment.

For example, this explicitly reruns B/C for the recorded dyad direction:

```bash
GOCE_INPUTS=reference python experiments/low_dimensional/code/run_three_split.py --model dyad
```

It writes a new `results_final/dyad_three_split_0.json` under the work directory
and records the selected fitting file's hash. This is an expensive simulation
command. It does not overwrite the reference file. Such a partial rerun is not
a complete `--source work` asset set. Use the reference asset command to inspect
the complete recorded study, or finish the fresh pipeline below.

## Inexpensive mathematical and implementation checks

These two commands use deterministic quadrature and finite differences only:

```bash
python experiments/low_dimensional/code/validate_analytic.py
python experiments/low_dimensional/code/test_ray_inference.py --derivatives-only
```

`validate_analytic.py` recomputes the Gaussian variance and response kernel,
threshold efficiencies and Sobol values, Gaussian remainder identity,
conditional entropy example, rare-event asymptotic, and feedback counterexample.
It writes `results_final/analytic_checks.json` and an optional standalone
`analytic_comparison.tex`. The derivative check writes
`checks/ray_derivative_checks.json`.

The following is a small numerical implementation check. It does simulate
1,000 paths for each model with a short burn-in and fits a two-coordinate
Gaussian synthetic example; it does not rerun a paper experiment:

```bash
python experiments/low_dimensional/code/test_implementation.py
```

It compares equations and random-noise ordering with the supplied original
simulators and checks the likelihood-ratio fitting calculation. The original
simulators use clipping, while the active production engine does not. The
parity sample must report no clipping-limit crossings before equality is
accepted. Their historical default burn lengths are not the production design.

Recorded-result arithmetic can also be checked separately:

```bash
python experiments/low_dimensional/code/check_delivery_uncertainty.py --source reference
python experiments/low_dimensional/code/check_final_certificates.py --source reference
```

Adding `--coverage` to the latter runs a separate seeded paired-binomial
diagnostic; it is not needed to rebuild the paper assets. Running
`test_ray_inference.py` without `--derivatives-only` reproduces the more expensive
Gaussian calibration-coverage diagnostic: 200 ensembles of 20,000 samples at
each of two probabilities, followed by a synthetic random-start comparison.
It does not prove universal interval coverage.

## Recompute the complete low-dimensional study

These commands generate new simulations and fits. They are substantially more
expensive than rebuilding assets. The defaults match the recorded design;
changing sample counts produces a different experiment. A full run creates
compressed fitting/validation caches as well as JSON results. The path caches
are not shipped. Allow enough memory and disk for the 100,000-path fitting and
200,000-path calibration/validation ensembles and their control branches.
Runtime depends on the model, compiler, and hardware, so the saved timing
fields should not be treated as runtime promises.

From the repository root:

```bash
export GOCE_WORKDIR=/absolute/path/to/fresh-goce-work
export GOCE_INPUTS=work
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1

python experiments/low_dimensional/code/validate_analytic.py
python experiments/low_dimensional/code/run_validation.py --model all
python experiments/low_dimensional/code/compare_directions.py --model all
python experiments/low_dimensional/code/run_three_split.py --model all
python experiments/low_dimensional/code/run_three_split.py --model topographic --replicate 1
python experiments/low_dimensional/code/run_three_split.py --model topographic --replicate 2
python experiments/low_dimensional/code/run_certified_targets.py
python experiments/low_dimensional/code/run_nested_initial.py
python experiments/low_dimensional/code/check_full_grid.py
python experiments/low_dimensional/code/check_random_only_starts.py
python experiments/low_dimensional/code/test_ray_inference.py
python experiments/low_dimensional/code/check_delivery_uncertainty.py --source work
python experiments/low_dimensional/code/check_final_certificates.py --source work
python experiments/low_dimensional/code/reproduce_assets.py --source work
```

`run_validation.py` creates the A-fitted thresholds and full-solve directions,
the earlier held-out/refinement results, and caches needed by
`compare_directions.py`. The direction comparison calibrates the event-score,
location, and location–scale amplitudes to the same empirical fitting target.
Its reported excesses are relative to the best empirical full-solve cost found,
not to a proven population optimum. The cache seed and sample size must match
the selected fitting record.

`run_three_split.py` calibrates each fixed direction on B, then independently
simulates C. It also computes the paired quantile bootstrap from C without
choosing the control on C. `run_certified_targets.py` reruns the prescribed B
sample with the larger calibration request and then tests on D. The nested
initial-state study uses 512 initial states and 512 continuations per state.
The whole-burn-in SPEKF grid check uses 40,000 coupled paths at three steps.
The random-start check reruns six nonlinear fitting comparisons.

The active production controls have 20 intervals per channel on `[0,4]`.
Production simulations apply no clipping and stop on nonfinite states. The
topographic model has two controlled channels; the other two have one.

| Model | Step | Burn-in | A paths | B paths | C pairs | A seed | B seed | C seed | D seed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dyad | 0.005 | 15 | 100,000 | 200,000 | 200,000 | 20261013 | 420001 | 430001 | 470001 |
| Topographic | 0.005 | 25 | 100,000 | 200,000 | 200,000 | 20261113 | 420101 | 430101 | 470101 |
| SPEKF-type | 0.0025 | 15 | 100,000 | 200,000 | 200,000 | 20261213 | 420201 | 430201 | 470201 |

D also has 200,000 pairs per model. The earlier validation ensemble uses
`A seed + 1`. Topographic repetitions add 1,000 or 2,000 to both B and C seeds.
Each low-dimensional ensemble uses one NumPy `default_rng(seed)` stream,
drawing arrays in the simulator's specified component/path order. This differs
from the Lorenz–96 per-path seed allocation. All other seeds and bootstrap
counts are stated in the corresponding driver and result manifest.

## Illustrations and historical methods

The two illustration PDFs are copied by the reference asset command because
they show example trajectories rather than estimated efficiencies. To generate
new versions with the historical illustrative algorithms, run:

```bash
python experiments/low_dimensional/illustrations/make_goalgrid_fig.py
python experiments/low_dimensional/illustrations/make_trajectory_fig.py
```

These commands simulate clipped illustrative paths and use the documented
historical parameters and seeds. They do not regenerate the production
experiments. The goal-grid illustration includes a reference-path threshold
calculation and path search and can take appreciable time. The long-trajectory
illustration uses its own 20-unit burn-in and 30-unit display window. Their
outputs overwrite only generated work-directory illustration files. The
published figures remain available unchanged in `reference/illustrations/`.

`legacy_parity/four_start_estimator.py` preserves the original four-start
algorithm described in the supplementary fitting details. It is not the active
stable solver used by the final low-dimensional protocol. Its comments now
state that population class ordering does not certify a fitted sample ratio.

## Curation and reproducibility scope

Recorded JSON files are unchanged, including older fields that are no longer
used in the current paper. Fresh fitting runs omit the earlier variance-ratio
and noisy-observation side calculations; their compatibility fields are
`shape_diagnostic: null` and `noisy_goals: []`. The final quantile diagnostic is
generated independently by `run_three_split.py`. This omission does not change
the fitting, direction, response, or grid-refinement algorithms. Old
manuscripts, PDF-specific audit scripts, review conversations, and unrelated
historical experiments are not part of this subtree.

The omitted calculations were after every retained stage in the fitting
driver. The variance calculation drew no random numbers, and observation noise
used its own generators with seeds 731 and 732. Removing them therefore does
not advance a stream used by retained calculations. Fresh-run total elapsed
time, omitted fields, and the resulting result-file hashes will differ from
the historical record.

The recorded environment was Python 3.13.5 with NumPy 2.3.5, SciPy 1.17.0,
Numba 0.65.1, and Matplotlib 3.10.8, using one BLAS thread. The archived
environment JSON includes historical document-build fields; they do not
describe the current repository's paper build. Packaging checks used Python
3.12.16 with the same four numerical-package versions. Frozen-result arithmetic
and figures can be rebuilt without rerunning the expensive studies. A fresh
run can differ in floating-point details, solver trajectories, and timing
across environments; preserve its output set and source hashes when reporting
new results.
