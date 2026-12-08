# Getting started

The package supports Python 3.12–3.15. It depends on JAX, whose compiled
runtime must be available for your Python version and platform. See the
[JAX installation guide](https://docs.jax.dev/en/latest/installation.html)
for platform details.

## Install from the repository

From the root of a checkout, create and activate a virtual environment, then
install the package:

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

Use `python -m pip install -e '.[parquet]'` instead if you also need Parquet
file support. The fit below uses in-memory data and requires no network or
data download once the package is installed.

## Run a first fit

```sh
python docs/reports/passenger_demand_methodology/fit_worked_example.py
```

The script supplies two observed counts and a small measurement mapping
that describes how each OD cell contributes to the counts. It fits a
Poisson gravity model with a fixed total for the origin, one free
destination contrast, and one fixed OD cell. It prints the optimizer
status, the fitted parameter, estimated OD demand, and observed and
modeled counts as JSON.

Compare `observed` and `modeled` in measurement order. The script checks
optimizer convergence and reports residuals and Poisson deviance. This
comparison is on the same two rows used for fitting. For a workflow with
real timetable data and holdout validation, continue to the
[runnable examples](../examples/index.md).
