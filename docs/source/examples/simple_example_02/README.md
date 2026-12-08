# Simple Example 02

Synthetic route-choice bus network. The reference data are in `data/`.

The checkout includes two small synthetic test fixtures in
`pre_processing/results/`: `demand.csv` (the prior OD demand) and
`measurements_boarding_alighting.csv` (boarding and alighting counts
generated from the true demand at `theta=1.0`). Tests read these files
directly, so they work without running the example first. To regenerate
them deliberately, run this command from the example directory:

```sh
python pre_processing/run_preprocessing.py --mode generate --theta 1.0
```

The other preprocessing outputs are local diagnostics and are ignored by Git.

`data/fixed_demand.csv` is the sparse list of OD/time-bin cells excluded from
estimation. A blank or omitted `fixed_flow` means zero; an explicit value fixes
the cell at that nonnegative flow. All estimation scripts read this file and
use the same reduced layout for Bayesian VI, maximum likelihood, and MAP.

To compare unregularized, ridge-to-prior, and scaled-ridge fixed-routing linear
least squares, run:

```bash
python estimation/run_linear_fixed_routing.py
```
