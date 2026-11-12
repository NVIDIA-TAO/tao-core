# khai developer targets (every package).
PY ?= python3

install:            ## E1: the editable khai distribution with every suite's dependencies (CPU)
	$(PY) -m pip install -e '.[apps,test]'

test:               ## E2: every suite (pytest, CPU)
	$(PY) -m pytest

test-fast:          ## the suites without process-spawning integration tests
	$(PY) -m pytest -m "not integration"

coverage:           ## every suite with line coverage of the package
	$(PY) -m pytest --cov=khai --cov-report=term-missing

schemas:            ## write the CV JSON Schemas (generated from the khai.core models; nothing is committed)
	$(PY) -m khai.core.cv schemas --out build/schemas

wheel:              ## the khai wheel
	$(PY) -m pip wheel --no-deps -w dist .

.PHONY: install test test-fast coverage schemas wheel
