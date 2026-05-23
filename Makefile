.PHONY: install test lint compile help download prepare train eval inference submit-dry-run log clean-artifacts

PYTHON ?= python
PRESET ?= conf/presets/ecg-digitiser-prepare-smoke.yaml

install:
	$(PYTHON) -m pip install -e ".[dev]"

test:
	PYTHONPATH=src $(PYTHON) -m pytest -q

lint:
	$(PYTHON) -m ruff check .

compile:
	$(PYTHON) -m compileall src

help:
	$(PYTHON) src/main.py --help

download:
	$(PYTHON) src/main.py download --preset $(PRESET)

prepare:
	$(PYTHON) src/main.py prepare --preset $(PRESET)

train:
	$(PYTHON) src/main.py train --preset $(PRESET)

eval:
	$(PYTHON) src/main.py eval --preset $(PRESET)

inference:
	$(PYTHON) src/main.py inference --preset $(PRESET)

submit-dry-run:
	$(PYTHON) src/main.py submit train --preset $(PRESET) --dry-run

log:
	$(PYTHON) src/main.py log --extension out,err --name-include ecg-digitiser

clean-artifacts:
	rm -rf outputs/* logs/* .pytest_cache .ruff_cache
