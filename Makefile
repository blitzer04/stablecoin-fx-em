PYTHON ?= .venv/bin/python

.PHONY: fetch build analysis test readme-figures all

fetch:
	PYTHONPATH=src $(PYTHON) -m sfx.fetch_all

build:
	PYTHONPATH=src $(PYTHON) -m sfx.build_panel

analysis:
	PYTHONPATH=src $(PYTHON) -m sfx.analysis

test:
	PYTHONPATH=src $(PYTHON) -m pytest

readme-figures:
	$(PYTHON) docs/readme_figures.py

all: fetch build analysis test
