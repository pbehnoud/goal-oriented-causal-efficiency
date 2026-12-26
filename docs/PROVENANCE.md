# Sources and preservation of the paper evidence

This package combines the reviewed manuscript with the archived numerical code and outputs that support it. It adds portable run paths, instructional examples, focused tests, and repository documentation. The package version is `0.1.0`; it is not a claim of a published article version or DOI.

## Source archives

| Material | Source archive | SHA-256 of the source ZIP |
| --- | --- | --- |
| Reviewed manuscript and supplement | `GOCE_submission_checked.zip` | `be47248c66c8648cf8bec68befb8b6a99a92ed70f3b949246267ec6d10a73d5b` |
| Low-dimensional code and recorded evidence | `GOCE_minor_reproducibility.zip` | `c666a571fe436422943f6e1fb99e0c34f4c16f6d2c23edc9094fa01270b3ba49` |
| Lorenz–96 code and recorded evidence | `GOCE_high_dimension_complete.zip` | `78ad7e1cc7a4e1c2630c5b45ffe72758d626965139cd6491363c4f93518498ab` |

The source ZIPs are identified here for traceability; users do not need to obtain them separately. The relevant files are included in this repository. Older manuscript drafts, private review exchanges, operating-system metadata, large regenerable path caches, and obsolete standalone report builders are excluded.

## Manuscript

All 89 supplied manuscript source and asset files are byte-identical to the reviewed project. The repository adds only `paper/README.md` and `paper/RIGHTS.md` in that directory. In particular, packaging does not change the manuscript wording, mathematical statements, numerical values, or figures.

| Document | SHA-256 |
| --- | --- |
| `paper/main.pdf` | `e9ea6957ff76005cd144f80c44880b47b3e2f77ba1f853c045cff4a2f0e6c5be` |
| `paper/supplement.pdf` | `f177e793a9b338a431dd907fe30482be770caa8635abaa556184e1494f4189e6` |

## Numerical records and code

The `reference/` directories retain the original recorded numerical results and their full-precision values. They include fitting/calibration settings, selected controls, independent test counts, diagnostic checks, and the recorded numerical environment. The study-specific manifests identify their original source paths. The repository-wide [reference manifest](reference_manifest.json) records the bytes and hashes of the shipped evidence and manuscript files.

The numerical software has been adapted to resolve its inputs relative to the repository and write new outputs under a chosen work-directory base. Study orchestration now checks its prerequisites, accepts explicit source selection, and reports missing data instead of waiting indefinitely. Large Lorenz–96 calibration caches can be regenerated from the recorded settings; cache metadata is checked before reuse. Import guards prevent importing plotting and driver modules from launching studies.

The mathematical objectives, likelihood ratios, score definitions, calibration equations, statistical formulas, published simulation settings, and archived results are preserved. Each study README documents the portability changes and any excluded legacy calculations. Read-only asset generation uses the archived evidence, including the full-precision values needed to regenerate the current endpoint GOCE columns.

Historical provenance records may name an earlier source layout or script checksum. They are preserved as records of the original numerical run; they do not describe the later portable packaging changes. Fresh runs record their own environment and result provenance. Archived and newly generated records are never silently combined.

## New examples and validation

The Gaussian cost example and small calibration example were added for this repository. Their outputs are educational demonstrations; they do not replace the paper's saved experimental results. The tests verify analytic identities and implementation behavior, including exact enumeration checks of the binomial certificates on small sample spaces.

The [validation record](VALIDATION.md) states which checks were executed. No full scientific experiment campaign was rerun to assemble this package. Recreating plots from saved numbers also does not independently validate the original simulation campaign.

The MIT license applies to code and software documentation. Manuscript rights remain unchanged, as explained in [NOTICE.md](../NOTICE.md).
