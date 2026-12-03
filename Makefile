# Guardian Drive - common tasks.  (Windows without make: run the commands after each target directly.)
PY ?= python

.PHONY: help install models test run-sim run-hil run-webcam range bench bench-quick verify docker clean

help:
	@echo "install      install with dev extras"
	@echo "models       download the detection + pose models"
	@echo "test         run the test suite"
	@echo "run-sim      run with simulated hardware and camera"
	@echo "run-hil      run the real GPIO driver code on simulated pins"
	@echo "run-webcam   run with your webcam and the real AI"
	@echo "range        attack lab: original design vs Guardian Drive"
	@echo "bench        reproduce docs/RESULTS.md (~5 min)"
	@echo "verify       verify the signed evidence chain"
	@echo "docker       build and run the demo container"

install:
	$(PY) -m pip install -e ".[dev]"

models:
	guardian-drive download-model

test:
	$(PY) -m pytest -q

run-sim:
	guardian-drive run --sim

run-hil:
	guardian-drive run --hil

run-webcam:
	guardian-drive run --camera opencv

range:
	guardian-drive range --report docs/RANGE_RESULTS.md

bench:
	$(PY) benchmarks/run_results.py

bench-quick:
	$(PY) benchmarks/run_results.py --quick

verify:
	guardian-drive evidence verify

docker:
	docker compose up --build

clean:
	rm -rf .pytest_cache build *.egg-info
	find . -name __pycache__ -prune -exec rm -rf {} +
