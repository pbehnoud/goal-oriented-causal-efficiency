# Paper results, code, and saved inputs

Figure and table numbers refer to the supplied main paper and supplement. Each experiment subtree contains its own detailed driver/results map. Paths below start at the repository root unless prefixed by a study abbreviation.

- **LD:** `experiments/low_dimensional/`
- **HD:** `experiments/lorenz96/`

Unqualified Python driver names in the tables are relative to the selected study's `code/` directory. The low-dimensional illustration scripts are in its separate `illustrations/` directory.

The publication assets are in `paper/`; regenerated assets go to the chosen work directory. `python scripts/reproduce.py --mode archived` runs the study postprocessors without new simulation.

## Main paper

| Item | Scientific content | Driver or source |
| --- | --- | --- |
| Figure 1 | Cost comparison and sample roles | `paper/figures_added/source/overview.tex`; supplied vector PDF. |
| Figure 2 | Fitting, calibration, testing, and optional certification workflow | `paper/figures_added/source/workflow.tex`; supplied vector PDF. |
| Figure 3 | Terminal, maximum, and occupation goals on illustrative paths | LD illustration scripts and final illustrative PDFs. These bounded display paths are separate from the quantitative studies. |
| Figure 4; Table 1 | Calibrated efficiencies and common/rare endpoint comparisons, including GOCE | LD `run_three_split.py`; `reference/results_final/*_three_split_0.json`. The asset generator recomputes the new GOCE columns from the full-precision probabilities and costs. |
| Figure 5 | Untouched paired delivery tests | LD `run_three_split.py`; test fields in the same saved outputs. |
| Table 2 | Requested-shift simultaneous lower confidence bounds | LD `run_certified_targets.py`; `reference/results_final/certified_targets.json`. |
| Figure 6 | Score/location/location–scale costs against the full best-found empirical fit | LD `compare_directions.py`; `reference/results/*_calibrated_directions.json`. |
| Figure 7; Table 3 | Lorenz–96 delivery and state-dimension scaling | HD `run_study.py`, `benchmark_equal_work.py`, and `summarize_results.py`; `reference/results/state_n*_r*.json` and timing checks. |

The scalar Gaussian constants in the main text are reproduced by `examples/gaussian_costs.py` and the retained low-dimensional analytic validation driver.

## Supplementary figures

| Item | Content | Driver or saved source |
| --- | --- | --- |
| Figure SM1 | Exact Gaussian GOCE and Sobol comparison | LD analytic validation and saved analytic checks; Gaussian asset generator. |
| Figure SM2 | Longer illustrative model trajectories | LD illustration drivers and supplied final illustrative PDF. |
| Figure SM3 | Occupation fraction-threshold comparisons | LD three-sample calibration outputs. |
| Figure SM4 | Quantile response and departure from translation | LD `run_three_split.py`; saved `shape` results and conditional paired-bootstrap outputs. |
| Figure SM5 | Goal variance remaining after fixing the initial state | LD `run_nested_initial.py`; `reference/results_final/nested_initial.json`. |
| Figure SM6 | Lorenz–96 calibrated efficiency | HD state-study outputs. |
| Figure SM7 | Reference simulation and equal-work timing | HD state-study timing fields and `benchmark_equal_work.py` outputs. |
| Figure SM8 | Lorenz–96 basis flexibility | HD `run_basis.py`; `reference/results/basis_r0.json`. |
| Figure SM9 | Calibrated score/full-fit cost ratios | HD state-study direction records. |

## Supplementary tables

| Items | Content | Driver or saved source |
| --- | --- | --- |
| SM1 | Pointwise endpoint comparisons, including occupation | LD three-sample comparison records. |
| SM2–SM4 | Calibration estimates and conditional intervals for the three nonlinear models | LD calibration fields in the three-sample outputs. |
| SM5–SM7 | Untouched direct tests | LD test fields in the three-sample outputs. |
| SM8 | Combined calibration/test delivery diagnostics | LD `check_delivery_uncertainty.py`; saved slopes and standard errors. |
| SM9–SM11 | Slope, weight, ESS, and residual diagnostics | LD calibration fields. |
| SM12 | Additional topographic B/C seeds | LD `run_three_split.py --model topographic --replicate 1` and `--replicate 2`. |
| SM13 | Interquantile scale response | LD saved `shape` results. |
| SM14 | Nested initial-state comparison | LD `run_nested_initial.py`. |
| SM15 | SPEKF burn-in and forecast refinement | LD `check_full_grid.py`; saved full-grid output. |
| SM16 | All Lorenz–96 score-direction replications | HD state-study records and summary. |
| SM17 | Timing components | HD state records; medians are computed column by column. |
| SM18 | Nested basis study | HD `run_basis.py`; one complete basis-study replication. |
| SM19 | Four requested-shift Lorenz–96 certificates | HD `run_certificates.py`; `reference/results/certificates.json`. |
| SM20 | Numerical integration refinement | HD `check_grid.py`. |
| SM21 | Maximum-event monitoring refinement | HD `check_monitoring_grid.py` and `run_monitoring_checks.py`. |
| SM22 | The values underlying main Figure 6 | LD calibrated direction comparisons. |

## Additional evidence and scope

The retained optimizer checks examine random starts and independently calibrated costs. The HD pilot records document the broader-initialization experiments discussed in the supplement, including unsuccessful cases; they are not substituted for the main conditional-forecast study.

The mathematical proofs are in `paper/supp_sections/proofs.tex`, with additional analytic examples in the other supplementary sections. Numerical tests check implementations and reported calculations; they do not prove the theorems or establish global optimality of an empirical solver.
