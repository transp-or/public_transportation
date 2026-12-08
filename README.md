# public_transportation

Python tools for modeling and analyzing public transportation systems.

## OD and route-choice estimation

The estimation layer supports variational Bayesian inference, maximum
likelihood, and maximum a posteriori estimation of OD demand and, optionally,
the assignment dispersion parameter. These likelihood-based methods share the
same differentiable assignment and negative-binomial measurement model. A
separate fixed-routing mode provides explicitly weighted and regularized linear
estimation when routing is held constant.

Selected OD/time-bin cells can be frozen through a sparse CSV file with columns
`origin_stop_id`, `dest_stop_id`, `time_bin_id`, and optional `fixed_flow`
(default zero). Frozen cells are not estimator parameters. Frozen-zero cells are
also removed from assignment demand and padded destination groups; positive
frozen cells remain as physical demand constants.

Each estimation result exposes a runtime profile reporting free, frozen-zero,
and frozen-positive counts, compact assignment size, and surviving destination
groups. The same metadata and compact-layout fingerprints are persisted with
result artifacts.

## Documentation

- [Getting started](https://github.com/transp-or/public_transportation/blob/main/docs/source/getting_started/index.md): install the
  package and run a small gravity fit.
- [User guides](https://github.com/transp-or/public_transportation/tree/main/docs/source/guides): prepare inputs, fit and
  validate models, and inspect results in the viewer.
- [Geneva tram walkthrough](https://github.com/transp-or/public_transportation/blob/main/examples/geneva_tram_daily_od/README.md):
  reproduce the workflow from public inputs through model comparison,
  final estimation, and viewer checks.
- [Passenger demand methodology report](https://github.com/transp-or/public_transportation/blob/main/docs/reports/passenger_demand_methodology/main.pdf)
  ([LaTeX source](https://github.com/transp-or/public_transportation/blob/main/docs/reports/passenger_demand_methodology/main.tex)):
  the reference for the implemented scheduled, fixed-routing gravity workflow.
- [Public API reference](https://github.com/transp-or/public_transportation/tree/main/docs/source/api),
  [developer reference](https://github.com/transp-or/public_transportation/tree/main/docs/source/developer), and
  [release notes](https://github.com/transp-or/public_transportation/blob/main/docs/source/release_notes.md).

See the [documentation build instructions](https://github.com/transp-or/public_transportation/blob/main/docs/README.md) to build the
Sphinx site with `make docs`. Open `docs/_build/html/index.html` after the
build.
