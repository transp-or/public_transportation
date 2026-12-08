.PHONY: build-gravity-viewer docs

SPHINXBUILD ?= python3 -m sphinx

build-gravity-viewer:
	python3 tools/gravity_viewer/build.py

docs:
	$(SPHINXBUILD) -W --keep-going -b html docs/source docs/_build/html
