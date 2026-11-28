ifeq ($(OS),Windows_NT)
VENV := .venv
PYTHON := $(VENV)/Scripts/python.exe
BASE_PY ?= py -3.13
else
VENV := .venv
PYTHON := $(VENV)/bin/python
BASE_PY ?= python3
endif

.PHONY: install test demo lint bench clean

install: $(PYTHON)
	$(PYTHON) -m pip install --no-input --progress-bar off --upgrade pip
	$(PYTHON) -m pip install --no-input --progress-bar off -e ".[dev]"

$(PYTHON):
	$(BASE_PY) -m venv $(VENV)

test: $(PYTHON)
	$(PYTHON) -m pytest

demo: $(PYTHON)
	$(PYTHON) scripts/run_pipeline.py --config-dir configs --output-dir outputs/demo

lint: $(PYTHON)
	$(PYTHON) -m ruff check src tests scripts

bench: $(PYTHON)
	$(PYTHON) scripts/run_pipeline.py --config-dir configs --output-dir outputs/bench --benchmark

clean:
	$(PYTHON) -c "import shutil,pathlib; [shutil.rmtree(p, ignore_errors=True) for p in ['outputs','.pytest_cache','.ruff_cache','src/shwfs.egg-info']]"
