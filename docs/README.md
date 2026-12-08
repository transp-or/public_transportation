# Documentation

The [Sphinx landing page](source/index.rst) connects the quick start, user
guides, runnable examples, methodology, API reference, developer reference,
and release notes. The runnable examples and their data keep their existing
locations in `docs/source/examples/` and the repository-level `examples/`.
Sphinx builds a landing page for the examples instead of rebuilding their
individual README files.

## Build the HTML locally

From the repository root, in an active Python environment:

```sh
python -m pip install -e . -r docs/requirements.txt
python -m sphinx -W --keep-going -b html docs/source docs/_build/html
```

`make docs` runs the same strict build. If necessary, set `SPHINXBUILD`
to the Sphinx command in your documentation environment. Open
`docs/_build/html/index.html` in a browser.

The generated HTML in `docs/_build/` is ignored by Git. Build it from the
source for each release; do not add it to the Python distribution.

See the [release runbook](releasing.md) for GitHub checks and PyPI setup.

## Maintain the sources

- `source/` contains the pages in the Sphinx site. Add new public pages to
  the appropriate navigation index.
- `reports/` holds the methodology LaTeX sources, its worked-fit script,
  and the PDF that Sphinx copies for download. Keep the PDF in sync with
  the LaTeX when updating the report.
- [`notes/`](notes/README.md) holds historical benchmark and investigation
  records for maintainers. They are outside the public Sphinx navigation.
