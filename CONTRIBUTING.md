# Contributing

For a numerical issue, include the command, Python and package versions, model, goal, seed, and relevant output. A small reproducible example is usually more useful than a large trajectory file. `python scripts/show_environment.py` prints the numerical environment.

Keep the archived evidence in `experiments/*/reference/` unchanged. Write new runs under `work/` or a separate directory selected with `GOCE_WORKDIR`. When an algorithm or statistical formula changes, document its effect on the paper and add a focused test.

Before proposing a change, run:

```sh
python scripts/verify_repository.py
python -m unittest discover -s tests -v
```

For changes affecting calibration or certification, retain the independent sample roles and distinguish the achieved shift from the requested shift. A sample-feasible fit is not a population optimality certificate.

The manuscript and citation metadata should be updated together when the author list, title, or publication details change.
