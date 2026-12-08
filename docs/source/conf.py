"""Configuration for the public documentation; build with an installed package."""

from importlib.metadata import version as package_version

project = "Public Transportation"
release = package_version("public_transportation")
version = release
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "myst_parser",
]
autodoc_typehints = "signature"
html_theme = "alabaster"
myst_enable_extensions = ["dollarmath"]

# Runnable examples keep their data and canonical README files in place. Sphinx
# builds only the examples landing page, not the nested checkout walkthroughs.
exclude_patterns = ["examples/*/**"]
