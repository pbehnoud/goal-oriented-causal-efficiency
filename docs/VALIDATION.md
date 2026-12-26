# Package validation

The checks below were run while preparing this repository. They check the portable software, the small examples, and the arithmetic in the archived records. The full paper experiments were not rerun.

## Executed checks

| Check | Result |
| --- | --- |
| `python -m unittest discover -s tests -v` | All 16 tests passed together. They cover analytic kernels and costs, indicator factorization, control restrictions, estimation/calibration interfaces, exact finite-sample certificate coverage on enumerated sample spaces, dependent pairs, and the example entry points. |
| `python examples/gaussian_costs.py` | Passed. Recovered `W = 1.3104613403`, `Var(x(T)) = 1.7971597463`, and linear-goal GOCE `0.7291846721`; generated JSON, CSV, and a plot. |
| `python examples/calibration_demo.py` | Passed with the default independent A/B/C/D samples. Generated the numerical record and plot. This is a synthetic demonstration, not an additional paper experiment. |
| `python scripts/reproduce.py --mode archived` | Both studies completed from shipped records. Generated numerical figures and tables in a separate work directory; no simulation, fitting, or calibration was run. |
| Low-dimensional `verify_reference.py` | All 22 original evidence/illustration hashes passed. Checked 30 calibrated cost/efficiency records, 12 endpoint GOCE values, 18 delivery comparisons, and six requested-shift certificates. Recomputed endpoint GOCE values agree with the current paper. |
| Low-dimensional implementation and dependency checks | Small path-parity checks passed for all three models, together with a synthetic Gaussian fit. Archived asset generation also passed with PyMuPDF imports blocked. |
| Lorenz–96 `audit_results.py --source reference` | Passed for 12 completed state configurations and 108 calibrated/tested controls, including disjoint A/B/C seed ranges and the certificate arithmetic. |
| Lorenz–96 small engine check | Passed NumPy/Numba path parity, thread/batch invariance, score nesting, zero-control branches, and the quadratic-drift energy identity. Maximum reported parity difference was approximately `1.78e-15`. |
| Lorenz–96 archived summary | Regenerated summary and figure-data JSON agree with the recorded values; the all-state CSV is byte-identical. All 82 original evidence files retain their checksums. |
| Manuscript comparison | All 89 supplied manuscript source and asset files are byte-identical to the reviewed project. Only repository README and rights files were added alongside them. |
| Citation and workflow metadata | `CITATION.cff` passed the Citation File Format 1.2.0 schema. The GitHub Actions YAML parsed successfully; events and Python-version matrix were checked. |
| Missing-input handling | Both studies reject incomplete generated input sets. Numerical input selection never falls back silently to archived data. |

The default calibration demonstration delivered approximately `0.991` times the requested uplift on C. The independently tested margin control delivered approximately `1.406` times the original request on D and certified that request. Its individual 95% lower bounds were approximately `eta >= 0.3617` and `rho >= 0.2025`. These values describe this demonstration seed and sample design; they are not population guarantees for arbitrary reruns.

## Repository integrity

Run:

```sh
python scripts/verify_repository.py
```

This checks required files, Python syntax, JSON parsing, local Markdown links, manuscript inputs, graphic dependencies, the intended per-file size limit, and every hash in [reference_manifest.json](reference_manifest.json). A failed hash identifies an edited or missing reference file; a new experiment belongs in the work directory instead.

The completed [repository check report](repository_checks.json) is included.

## Environment and scope

Packaging checks used Linux and Python 3.12.16 with NumPy 2.3.5, SciPy 1.17.0, Numba 0.65.1, llvmlite 0.47.0, and Matplotlib 3.10.8. The [packaging environment record](packaging_environment.json) and each study's original environment record are included. The original archived computations used Python 3.13.5.

The GitHub workflow is configured for Python 3.12 and 3.13. It has not been executed on a remote GitHub runner as part of packaging. Its results will appear after upload. Native Windows and a fresh full numerical campaign were not tested here. No manuscript build was needed for this package because the reviewed PDFs and their unchanged sources were supplied.

These checks support reproducibility and implementation correctness. They do not establish global optimality of an empirical fit or transfer a simulated-law certificate to the continuous-time SDE.
