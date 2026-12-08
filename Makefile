PYTHON ?= .venv/bin/python

.PHONY: fetch build analysis test all

fetch:
	PYTHONPATH=src $(PYTHON) -m sfx.fetch_all

build:
	PYTHONPATH=src $(PYTHON) -m sfx.build_panel

analysis:
	PYTHONPATH=src $(PYTHON) -m sfx.analysis

test:
	PYTHONPATH=src $(PYTHON) -m pytest

all: fetch build analysis test
