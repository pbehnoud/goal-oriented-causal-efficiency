PYTHON ?= python

.PHONY: check examples assets paper

check:
	$(PYTHON) scripts/verify_repository.py
	$(PYTHON) -m unittest discover -s tests -v

examples:
	$(PYTHON) examples/gaussian_costs.py
	$(PYTHON) examples/calibration_demo.py

assets:
	$(PYTHON) scripts/reproduce.py --mode archived

paper:
	cd paper && sh build.sh
