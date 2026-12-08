# Geneva tram OD estimation: a reproducible walkthrough

Estimate how many passenger journeys start at one station and end at another
on Geneva tram lines 12, 14, and 18. Boarding and alighting counts measure
events on individual lines, including transfers. The origin–destination
(OD) matrix instead describes complete journeys on a typical service day.
The walkthrough shows how to go from those raw counts and a timetable to a
fitted OD matrix, evaluate the result, and inspect it in the viewer.

Run the shell commands from the repository root with `uv` and Python
3.12–3.14. Unless otherwise stated, data and output paths below are relative
to `examples/geneva_tram_daily_od/`. Generated outputs are ignored by Git.
Use a fresh `--output-dir` for a rerun and pass that folder to the next
script via the appropriate input option. If you already have
`fit_results/viewer-run/`, you can go straight to
[opening the saved bundle](#step-9-open-the-viewer).

- [Prepare inputs and the linear mapping](#step-1-locate-the-raw-data-and-set-up-python)
- [Estimate, compare, and select models](#step-4-estimate-and-compare-eight-demand-specifications)
- [Fit and analyze the final model](#step-6-fit-the-selected-poisson-model-on-all-five-days)
- [Generate the bundle and use the GUI](#step-8-generate-the-viewer-bundle)
- [Optional experiments and provenance](#optional-experiments-and-provenance)

## Step 1: Locate the raw data and set up Python

**(i) Objective.** Start from the exact public snapshots used in the example
and install the locked software environment. A fresh checkout already contains
the required data; downloading a new timetable or a newer count export would
change the inputs.

**(ii) Script to run.**

```sh
uv sync --frozen
```

**(iii) Data read.**

| Input in `raw_data/` | Source and coverage |
| --- | --- |
| `tpg-counts-20260602.csv` | TPG Open Data, [daily boardings and alightings by stop and line](https://opendata.tpg.ch/explore/dataset/montees-par-arret-par-ligne/). The [2 June CSV export](https://opendata.tpg.ch/api/explore/v2.1/catalog/datasets/montees-par-arret-par-ligne/exports/csv?where=date%20%3D%20date%272026-06-02%27%20AND%20ligne%20IN%20%28%2712%27%2C%2714%27%2C%2718%27%29&delimiter=%3B) contains 186 final rows (`donnees_definitives=True`) for the three tram lines. |
| `tpg-counts-202606-midweek.csv` | The [June midweek export](https://opendata.tpg.ch/api/explore/v2.1/catalog/datasets/montees-par-arret-par-ligne/exports/csv?where=date%20%3E%3D%20date'2026-06-02'%20AND%20date%20%3C%3D%20date'2026-06-30'%20AND%20indice_jour_semaine%20IN%20(2%2C3%2C4)%20AND%20ligne%20IN%20('12'%2C'14'%2C'18')&delimiter=%3B) covers Tuesday–Thursday services from 2 through 30 June on lines 12, 14, and 18. |
| `tpg-stops.csv` | TPG Open Data, [stop register](https://opendata.tpg.ch/explore/dataset/arrets/) ([CSV export](https://opendata.tpg.ch/api/explore/v2.1/catalog/datasets/arrets/exports/csv?delimiter=%3B)), with TPG stop codes and DiDok IDs where available. |
| `weekday_schedule.json` | Audit of active trip IDs for candidate June dates, derived from the pinned national GTFS service calendar and exceptions. |
| `gtfs/` | A roughly 2 MiB extract of SKI's [Swiss GTFS timetable 2026](https://data.opentransportdata.swiss/dataset/timetable-2026-gtfs2020), from the [29 May 2026 Mobility Database snapshot](https://files.mobilitydatabase.org/mdb-2898/mdb-2898-202605290027/mdb-2898-202605290027.zip). The seven tables contain agencies, routes, trips, calendar exceptions, stops, stop times, and transfers for the selected service. Source: opentransportdata.swiss. |

`uv` itself reads the repository's `pyproject.toml` and `uv.lock`.
The optional national archive (about 155 MiB) is needed only for the
[provenance checks](#optional-experiments-and-provenance).

**(iv) Output generated.** The project virtual environment. The raw inputs
remain unchanged. Their hashes are listed at the end of this walkthrough.

## Step 2: Match the reference counts to the full-day timetable

**(i) Objective.** Put the public counts and scheduled events on the same
station and line identifiers. The script joins TPG stop codes to GTFS parent
stations via DiDok on the relevant line. Where multiple source stop codes
map to one station–line pair, it adds their published counts and preserves
the decimals. Boarding and alighting remain separate channels. The script
checks that every scheduled station–line pair has observations and that
positive counts have at least one eligible scheduled event.

**(ii) Script to run.**

```sh
uv run --frozen python examples/geneva_tram_daily_od/preprocess.py
```

**(iii) Data read.** The pinned `raw_data/gtfs/` extract, the 2 June count
CSV, and the TPG stop register. The script verifies the input hashes and
keeps complete stop sequences, including times above 24:00 for trips that
finish after midnight.

**(iv) Output generated.** In `prepared_data/`:

- `gtfs/`: the verified copy of the compact timetable.
- `matched_daily_station_counts.csv`: 176 daily measurement rows at 88
  station–line pairs, with source stop codes and eligible scheduled-event
  counts.
- `stop_match_audit.csv`: the match result and counts for all 186 source
  rows. Two unmatched depot rows are excluded: line 12 Dépôt Bachet (zero
  counts) and line 18 Dépôt En-Chardon (3.25 alightings).
- `summary.json`: 1,111 trips, 29,510 stop-time rows, measurement totals,
  and input checksums.

## Step 3: Prepare the five-day panel and linear mapping

**(i) Objective.** Build a reusable mapping from daily OD demand to the
counts it would produce. The script selects **2, 3, 9, 10, and 23 June
2026**, which share the same scheduled trips in the pinned feed. Three
station–line pairs have changing source stop-code coverage and are excluded
on every date. This leaves **170 comparable channels per date** and
**850 observations**. Missing source counts are left out rather than
filled with zeros.

The time-expanded network represents scheduled events and connections.
OD endpoints are parent stations, while the transfer costs use the
original arrival and departure platforms. Transfers require a gap of
**2 to 15 minutes**. For different platforms, walking time is estimated
from the two straight-line legs via the centroid of the served platforms,
at 1.2 m/s. Walking minutes get weight 1.0 and remaining scheduled waiting
minutes weight 1.5. Same-platform walking time is zero. This proxy sets a
transfer cost; eligibility comes from the scheduled gap, without an
extra walking-time test or pair-specific GTFS transfer rules. The
route-choice dispersion is fixed at **1 generalized minute**. This
dispersion is distinct from the travel-time coefficient fitted or fixed
in the demand model.

For each directed OD pair, the script propagates one unit of demand
using the destination-specific route probabilities. A matrix entry is
the expected number of events in one boarding or alighting channel
per journey for that OD pair. A transfer produces an alighting on the
incoming line and a boarding on the outgoing line; staying on the vehicle
produces neither. Multiplying the matrix by the OD vector gives the
modeled count channels before any measurement-model adjustments. The
same daily mapping and typical-day OD vector are used for all five dates.

**(ii) Script to run.**

```sh
uv run --frozen python examples/geneva_tram_daily_od/prepare_weekday_mapping.py
```

**(iii) Data read.** `prepared_data/gtfs/` and
`matched_daily_station_counts.csv` from Step 2, plus
`raw_data/tpg-counts-202606-midweek.csv`, `tpg-stops.csv`, and
`weekday_schedule.json`.

**(iv) Output generated.** In `weekday_mapping/`:

| File | Purpose |
| --- | --- |
| `linear_mapping.npz` | The **170 × 3,906** daily response matrix. |
| `measurement_index.csv`, `od_index.csv` | Canonical station–line–event row order and directed OD column order. |
| `counts.csv` | The 850 date-specific observations in aligned order. |
| `gravity_features.json`, `od_layout.json` | Demand-model inputs, including assignment-weighted journey time, and the OD coordinate layout. |
| `date_selection.csv`, `count_coverage.csv` | Audit of selected or excluded dates and count coverage. |
| `manifest.json` | Data and artifact checksums, dimensions, fingerprints, and routing settings. |

## Step 4: Estimate and compare eight demand specifications

**(i) Objective.** Compare what the demand model learns from origin
production, destination attractiveness, and assignment-weighted journey
time. Fit each of the four structures below with both Poisson and
negative-binomial count criteria. The positive time coefficient penalizes
longer journeys. The fractional published counts are used as-is, so both
likelihoods serve as working fit criteria. Poisson gives a mean-based
variance; negative binomial estimates one common size parameter to allow
extra count variation.

| Specification | Estimated station effects | Travel-time coefficient |
| --- | --- | --- |
| Origin-only | Production by origin | 0 |
| Factorized | Production by origin and attractiveness by destination | 0 |
| Estimated-time | Production by origin and attractiveness by destination | Estimated as a positive parameter |
| Fixed-time | Production by origin and attractiveness by destination | Fixed at 0.08 per minute for this comparison |

All eight fits use the same platform-aware routing and the same split:
calibrate on **2, 3, 9, and 10 June** and reserve **23 June** for testing.
This measures prediction on another day with the same scheduled service
and measured channels. The separate station holdout in the optional
experiments asks a different question.

**(ii) Script to run.**

```sh
uv run --frozen python examples/geneva_tram_daily_od/compare_weekdays.py
```

**(iii) Data read.** The prepared timetable and reference count channels,
the June midweek counts, the stop register, and the schedule audit. This
comparison script builds one response with the same routing rules as
Step 3 and shares it across eight fits; it does not read the saved NPZ.
Steps 5 and 6 do read that artifact.

**(iv) Output generated.** `fit_results/weekday-comparison/` contains:

- `comparison.csv`: fit status, parameters, daily OD totals, and
  calibration, held-out, and held-out Bel-Air error metrics.
- `date_selection.csv`, `count_coverage.csv`, and `design.json`: the
  observation panel, split, routing identity, and count-only benchmark
  (predict each held-out count from its four training-day values).
- One folder per model with `summary.json`, `parameters.csv`,
  `od_demand.csv`, and `predicted_measurements.csv`. `od_pairwise.csv`
  compares OD patterns across fits.

The reference 23 June WAPE values were:

| Specification | Poisson | Negative binomial |
| --- | ---: | ---: |
| Origin-only | 47.21% | 53.75% |
| Factorized | 26.38% | 29.63% |
| Estimated-time | 9.78% (iteration limit) | 10.05% (iteration limit) |
| Fixed-time at 0.08 | 19.27% | 19.97% (iteration limit) |

The script writes returned iterates and exits nonzero if any fit fails;
inspect the status column before interpreting a score or a coefficient.
The converged fixed-coefficient comparison in Step 5 checks travel-time
sensitivity independently of these nonconverged iterates.

## Step 5: Profile travel-time sensitivity across five held-out days

**(i) Objective.** Check whether the choice of travel-time coefficient
depends on the validation date and whether OD estimates move as the
coefficient changes. For each of five fixed coefficient values and two
likelihoods, fit on four dates and predict the fifth. Rotate the held-out
date through all five dates: **50 fits**. Skip this step only if you want to
reproduce the published final fit and viewer using the already selected
coefficient rather than repeat the model-selection analysis.

**(ii) Script to run.**

```sh
uv run --frozen python examples/geneva_tram_daily_od/profile_weekdays.py
```

**(iii) Data read.** The checksummed mapping, aligned counts, gravity
features, and OD layout in `weekday_mapping/`. The script does not use
the returned iterates from Step 4 or rebuild the routing.

**(iv) Output generated.** In `fit_results/weekday-profile/`,
`design.json` records the experiment; each date/likelihood/coefficient
folder has a fit summary, parameters, and OD demand. The comparison
tables are:

- `fold_scores.csv`, `out_of_fold_predictions.csv`, and
  `fold_winners.csv`: held-out count performance by date, including
  separate Bel-Air errors in the fold scores.
- `pooled_scores.csv` and `count_average_benchmark.csv`: aggregate scores
  and the count-only comparison.
- `od_stability_across_folds.csv` and `od_sensitivity_within_fold.csv`:
  differences in total demand and OD shares. Share distance is half the
  sum of absolute differences between normalized OD shares; it describes
  how much of the total journey share moves between pairs.

Pooled held-out WAPE is total absolute error divided by observed count
volume across all five held-out dates:

| Travel-time coefficient (per minute) | Poisson | Negative binomial |
| ---: | ---: | ---: |
| 0.350 | 8.662% | 9.268% |
| 0.375 | 8.636% | 9.227% |
| 0.400 | 8.628% | 9.195% |
| 0.425 | **8.624%** | 9.168% |
| 0.450 | 8.629% | **9.150%** |

The selected **Poisson model at 0.425 per minute** has the lowest pooled
WAPE on this grid, by a small margin over Poisson at 0.450. The count-only
benchmark scores **7.65%** because it can predict each channel directly
from its training-day average; it supplies no OD matrix. At a fixed
coefficient of 0.450, changing the training dates moves about **1–2%**
of normalized demand between OD pairs. Changing the coefficient from
0.350 to 0.450 within a fold moves about **10%**. Stability across dates
does not remove sensitivity to the model assumptions.

## Step 6: Fit the selected Poisson model on all five days

**(i) Objective.** Estimate one final typical-day OD vector from all
**850** observations using the factorized time-sensitive Poisson
specification, with the coefficient fixed at **0.425 per minute** and
unit observation scale. This is the final calibration, not a new
holdout experiment.

**(ii) Script to run.**

```sh
uv run --frozen python examples/geneva_tram_daily_od/fit_final.py
```

**(iii) Data read.** The checksummed daily mapping, five-day counts,
features, and OD layout from Step 3. The selected coefficient is fixed
in the script; it does not need the comparison output folders.

**(iv) Output generated.** In `fit_results/final-five-day/`:

- `fit_result.json`: the converged estimator result used by the viewer
  exporter, linked to the mapping manifest.
- `summary.json`: acceptance status, scaled gradient, fit metrics,
  Bel-Air diagnostics, and largest estimated OD pairs.
- `parameters.csv`: fitted parameters on their raw and physical scales.
- `predicted_counts.csv`: observed counts, modeled means, and signed
  residuals for all 850 rows; `count_fit_by_day.csv` summarizes errors
  by date.
- `od_demand.csv`: 3,906 directed OD estimates and station labels;
  `od_marginals.csv`: totals leaving and reaching each station.

## Step 7: Analyze convergence, count fit, and OD estimates

**(i) Objective.** Determine what the fit reproduces, where it misses,
and which conclusions are sensitive to the demand specification.

**(ii) Script to run.** No separate optimizer or analysis script is needed
for this step. Open the files below in a text editor or CSV reader and:

1. Check `success`, `status`, and the scaled gradient in `summary.json`.
   The reference fit passes the **10⁻⁶** scaled-gradient threshold.
2. Compare observed and modeled totals, then inspect WAPE, MAE, and RMSE
   in `count_fit_by_day.csv`. WAPE measures error relative to observed
   volume; MAE is the average absolute row error in events; RMSE gives
   larger errors greater weight. Equal total counts can coexist with
   large errors at individual stops.
3. Filter `predicted_counts.csv` by date, line, station, and measurement
   type. Sort by the absolute residual to find the largest misses.
   The saved residual is **observed minus modeled**: positive means
   underprediction and negative means overprediction. For Bel-Air, use
   parent station `Parent8587387` and compare boarding and alighting
   rows separately.
4. Sort `od_demand.csv` by `daily_journeys` to find the largest directed
   pairs. Compare those flows and the station marginals to the profile
   outputs from Step 5 before interpreting an individual OD estimate.

**(iii) Data read.** The final summary, daily and row-level counts,
OD matrix and marginals from Step 6, and, if generated, the held-out
predictions and OD sensitivity tables from Steps 4–5.

**(iv) Output generated.** No new file is required. The reference fit
matches an observed total of about **2,067,987 boarding and alighting
events** over the five dates. In-sample WAPE is **7.44%**, MAE is about
**181 events per row**, and Bel-Air WAPE is **5.82%**. The OD matrix
contains **204,244 journeys per typical service day**. Its largest pairs
are:

| Origin → destination | Estimated daily journeys |
| --- | ---: |
| Bel-Air → gare Cornavin | 6,216 |
| gare Cornavin → Bel-Air | 5,302 |
| gare Cornavin → Lyon | 3,221 |
| gare Cornavin → Coutance | 3,164 |

These are inferred flows for the three-line subnetwork. Count fit and
held-out count performance constrain the operator's response, but
different OD vectors can generate similar counts. Use the sensitivity
tables when judging individual OD flows; neither calibration counts
nor the holdout directly validate those flows.

## Step 8: Generate the viewer bundle

**(i) Objective.** Convert the saved model outputs into a browsable bundle
and prepare the sources for on-demand contribution and path queries.
The exporter checks that the saved mapping reproduces the saved count
predictions and copies its nonzero entries into the viewer's temporal-block
format. It recreates the demand-independent routing state from the pinned
GTFS and checks the assignment fingerprint. It does not refit or rebuild
the linear response.

**(ii) Script to run.**

```sh
uv run --frozen python examples/geneva_tram_daily_od/export_viewer.py
```

Run this once per output directory. Pass `--fit-dir`, `--mapping-dir`,
or `--output-dir` if you used custom locations. A CSV-only historical
fit is insufficient: the exporter requires `fit_result.json`.

**(iii) Data read.** The serialized fit from Step 6, the saved mapping
and its indices and observations from Step 3, and the pinned GTFS tables
from `raw_data/gtfs/`.

**(iv) Output generated.** Keep `fit_results/viewer-run/` together:

- `bundle/`: `bundle_manifest.json`, fit reports and prediction tables,
  the network map, and partitioned display data.
- `mapping/` and `viewer_fit.json`: checksummed mapping and fit provenance
  used by the contribution queries.
- `routing.npz` and `routing_manifest.json`: graph and link-choice
  probabilities used by the path queries.

The exporter refuses to replace an existing run. It saves neither a
complete contribution table nor precomputed itinerary lists.

## Step 9: Open the viewer

**(i) Objective.** Start the local service and load the existing portable
bundle, without repeating Step 8.

**(ii) Script to run.**

```sh
uv run --frozen python examples/geneva_tram_daily_od/export_viewer.py --serve
```

Open [the local viewer](http://127.0.0.1:8765/), click
**Select a viewer-bundle directory**, and select
`examples/geneva_tram_daily_od/fit_results/viewer-run/bundle`, the
folder containing `bundle_manifest.json`. Keep the terminal running
while using the viewer. For a custom run folder, pass the same
`--output-dir` used at generation. If you choose a different `--port`,
use it in the browser URL and update **Local query service** in the
query panels if needed.

**(iii) Data read.** The service opens the saved files in `viewer-run/`.
The browser reads the selected `bundle/` directory and fetches
on-demand results from the local service.

**(iv) Output generated.** **Bundle summary** shows **3,906 OD rows**
and **850 measurements**. The browser displays the read-only report,
map, and explorers. No fit or bundle file is changed.

## Step 10: Explore demand, stations, and the map

**(i) Objective.** See where fitted journeys start and end, how demand
varies by OD pair, and how to select the same locations on the map.

**(ii) Script to run.** No additional script; use the browser:

- **Bundle summary**, the fit diagnostics, and **Data preview** show
  the model, provenance, diagnostic summaries, and sample table rows.
- In **Demand explorer**, select the departure interval and optionally
  an **Origin** and **Destination**. Use **Load selected partition** to
  load the selection, **Load 50 more** or **Load all matching rows** to
  extend it, and the page buttons to browse. Column sorting applies
  to the loaded selection.
- Select an origin to see **Modeled trips leaving the selected origin**
  as a table and bar chart. It includes all destinations and intervals,
  independently of the filters applied to the OD list.
- In **Network map → OD selection**, click a stop and choose **Set as
  origin** or **Set as destination**. The click alone does not assign
  either endpoint; the chosen action updates only that endpoint. Use
  the Demand explorer selectors to replace or clear it. **Reset map
  view** returns to the full-network extent without clearing selections.
  Line geometry provides network context; it does not show assigned
  passenger volumes.
- Switch to **Measurement** mode and click a measured stop to inspect
  its count rows. Use **Previous rows** or **Next rows** if needed.
  A stop without matching rows reports that no measurements are available.

**(iii) Data read.** Bundle reports, OD partitions, origin departure
totals, network geometry, and the measurement lookup for a selected stop.
The OD departure interval is the whole service day; the five calendar
dates label count observations, not five different OD matrices.

**(iv) Output generated.** The selected demand table, origin totals,
map highlights for the chosen endpoints, or the observed and modeled
counts for the chosen measurement. These are read-only browser views.

## Step 11: Load the Gravière OD contributors

**(i) Objective.** Verify that the viewer can decompose one modeled count
into the OD pairs that contribute to it.

**(ii) Script to run.** No additional script; keep the local service running.

1. Under **Network map**, choose **Measurement**. Find **Meyrin,
   Gravière** (`Parent8594961`) on the northwest branch. Hover over the
   marker to confirm its name and ID, then click. If a drawn line overlaps
   the marker, zoom in or click the edge of the teal circle.
2. Under **Measured flows by OD pair**, set **What do you want to look
   up?** to **Measured row → contributing OD pairs**. In
   **Measurement row**, choose **boarding · 14 · period 2026-06-02 ·
   Parent8594961** (row 104).
3. Keep **Rows per page** at **50** and click **Load OD contributors**.
   Use **Next contributors** to see the rest. Scroll right to see the
   linear-flow and modeled-mean contribution columns.
4. To query in reverse, choose **OD pair → affected measured rows**,
   select the departure interval, origin, and destination, and click
   **Load affected measurements**.

**(iii) Data read.** The bundle's stop-to-measurement lookup, the fitted
OD demand, and the saved mapping for the selected measurement or OD
cell.

**(iv) Output generated.** Row 104 shows **3,089.68 observed** and
**2,993.97 modeled** boardings. The first page contains **50 of 62
contributors**, largest modeled-mean contribution first. The components
decompose the modeled mean; the observed count is shown separately.
Fixed offsets, additive terms, and the mean-floor adjustment are
reported separately from individual OD contributions.

![Gravière line 14 boarding results, showing the observed count, modeled mean, and the first ranked OD pairs](images/graviere-od-contributors.jpg)

[See the contribution columns](images/graviere-contribution-values.jpg)
for the same rows.

## Step 12: Highlight a Bel-Air → Cornavin path at 1%

**(i) Objective.** See individual scheduled itineraries that the saved
route-choice model assigns to a selected OD pair, and verify the map
highlight.

**(ii) Script to run.** No additional script; keep the local service running.

1. In **Demand explorer**, keep the sole **Departure time interval**
   selected (`00:00–26:13:02`, local schedule time). Set **Origin** to
   **Genève, Bel-Air** (`Parent8587387`) and **Destination** to **Genève,
   gare Cornavin** (`Parent8587057`). Use the IDs if the selectors
   display IDs without names.
2. Under **Modeled paths between selected stops**, set **Minimum path
   probability (%)** to **1**, then click **Show modeled paths**.
3. Expand **Path 1** (about **1.14%**, **0 transfers**) and click
   **Show on map**. The button changes to **Shown on map**. Choose a
   different path to replace the line, **Clear map highlight** to
   remove it, or **Reset map view** to restore the network extent.

**(iii) Data read.** The saved time-expanded graph, link-choice
probabilities, and canonical OD interval. Path probability is conditional
on the selected pair and interval; the threshold applies to each complete
scheduled itinerary individually.

**(iv) Output generated.** Expect **six qualifying paths** at or above
1%. The viewer lists their probabilities and legs; the first path draws
a **thick pink line** through **Bel-Air → Coutance → gare Cornavin** and
zooms to those stops. The line connects stop coordinates, and distinct
departures can share the same stop sequence. No path list is saved.

![The first Bel-Air to Cornavin itinerary through Coutance, highlighted in pink on the Geneva network map](images/bel-air-cornavin-highlight.jpg)

## Optional experiments and provenance

These branches investigate routing or validation choices. They are not
prerequisites for the final fit or the viewer. Use fresh output paths
to keep the results of different experiments separate.

### Optional A: Fit the earlier station-collapsed model

**(i) Objective.** Establish a single-day baseline and test the effect of
route-choice dispersion and transfer eligibility. This model collapses
platforms to their parent station, regularizes scheduled dwell and ride
times to be strictly positive where necessary, and allows inter-line
same-station transfers up to 15 minutes. It uses one service-day OD bin,
unit observation scale, a travel-time coefficient of 0.08 per minute,
ridge strength 1 for the origin and destination station effects, and a
negative-binomial criterion with size fixed at 100. All 176 rows enter
calibration.

**(ii) Script to run.**

```sh
# Original baseline: theta 5 generalized minutes, no minimum transfer gap.
uv run --frozen python examples/geneva_tram_daily_od/fit_gravity.py \
  --output-dir examples/geneva_tram_daily_od/fit_results/station-collapsed

# Sensitivity run: theta 1 generalized minute, still no minimum gap.
uv run --frozen python examples/geneva_tram_daily_od/fit_gravity.py \
  --routing-theta 1 --maximum-iterations 2200 \
  --output-dir examples/geneva_tram_daily_od/fit_results/theta-1

# Hold theta at 1 and impose the two-minute minimum for Optional B.
uv run --frozen python examples/geneva_tram_daily_od/fit_gravity.py \
  --routing-theta 1 --minimum-transfer-seconds 120 --maximum-iterations 2200 \
  --output-dir examples/geneva_tram_daily_od/fit_results/theta-1-min120
```

**(iii) Data read.** The compact timetable and matched single-day counts
in `prepared_data/`. The two-minute minimum filters transfer links;
these runs use neither platform walking costs nor pair-specific GTFS
transfer rules.

**(iv) Output generated.** Each run writes `summary.json`,
`od_demand.csv`, `parameters.csv`, and `predicted_measurements.csv`.
The predictions include observed counts, modeled means, directly
reassigned flows, signed residuals, and a breakdown into transfers and
journey starts or ends. Check `success` and `status`; a returned iterate
is written even when the convergence criterion was not met.

### Optional B: Reassign saved demand with platform-aware costs

**(i) Objective.** Isolate the effect of pricing cross-platform walking
using the method in Step 3. Keep the two-minute minimum, 15-minute
maximum, and the earlier fitted OD demand fixed, and compare counts
before and after reassigning. No optimizer runs.

**(ii) Script to run.**

```sh
uv run --frozen python examples/geneva_tram_daily_od/reassign_platforms.py \
  --fit-dir examples/geneva_tram_daily_od/fit_results/theta-1-min120
```

**(iii) Data read.** The prepared GTFS and three files from the earlier
fit: `summary.json`, `od_demand.csv`, and `predicted_measurements.csv`
(which includes the reference counts). Use the converged two-minute fit
from Optional A.

**(iv) Output generated.** `fit_results/platform-reassignment/` contains
`row_comparison.csv` and `summary.json` with count errors, transfer
breakdowns, and network-wide and Bel-Air comparisons. The script checks
that blocked links carry zero flow and that the unchanged demand
reaches its destinations.

### Optional C: Compare the eight models on a station holdout

**(i) Objective.** Test extrapolation to unmeasured stations rather than
to another date at known stations. A fixed-seed draw withholds **13 whole
stations**, including all their lines and measurement types. Bel-Air
stays in calibration and is reported separately. The eight specifications
use shared platform-aware routing and a two-minute minimum.

**(ii) Script to run.**

```sh
uv run --frozen python examples/geneva_tram_daily_od/compare_gravity_models.py
```

**(iii) Data read.** The reference day's prepared counts and GTFS from
Step 2. The script builds one platform-aware response for the eight fits.

**(iv) Output generated.** `fit_results/gravity-comparison/` contains
`station_split.csv`, `design.json`, `comparison.csv`,
`od_pairwise.csv`, and each model's summary, parameters, predictions,
and OD matrix. Compare scores only across models using the same split.
Inspect convergence before interpreting them; station holdout and
day holdout test different kinds of generalization.

### Optional D: Reproduce the compact GTFS and weekday schedule audit

**(i) Objective.** Verify that the packaged GTFS tables come from the
pinned national snapshot and check which candidate dates share the
same scheduled trips.

**(ii) Script to run.** Put `mdb-2898-202605290027.zip` from Step 1 in
`raw_data/` before running:

```sh
uv run --frozen python examples/geneva_tram_daily_od/preprocess.py \
  --from-national-gtfs \
  --output-dir examples/geneva_tram_daily_od/prepared_data_upstream

uv run --frozen python examples/geneva_tram_daily_od/compare_weekdays.py \
  --audit-national-gtfs examples/geneva_tram_daily_od/raw_data/mdb-2898-202605290027.zip
```

The second command prints the audit; use `--audit-output` to save it
to a separate JSON file. It exits without fitting.

**(iii) Data read.** The pinned national GTFS archive, including service
calendars and exceptions, and the bundled raw count inputs. The archive
is ignored by Git and unnecessary for all other steps.

**(iv) Output generated.** A new prepared directory with the rebuilt
timetable, matched counts, stop-match audit, and checksums, plus the schedule audit JSON
from the second command. The rebuild checks that the extracted GTFS
tables match the packaged extract byte for byte without changing the
bundled inputs.

### Raw-data SHA-256 checksums

The seven compact GTFS checksums are pinned in `preprocess.py` and
recorded in its output `summary.json`. The source CSV and archive
checksums are:

```text
11f7a72a4b64956aeae94947b541b01e7659e42fbd082b068dd1a8731e50ba91  tpg-counts-20260602.csv
b7c2ec20083a80478b8c0a8f00ac4b798f1c0db63f557cb9e977e8e5c62566a9  tpg-stops.csv
8ad108f373079469339c3a2a991ffadb16bb1deab531db6e5d4b497827bf246e  tpg-counts-202606-midweek.csv
c6f06bdad9f20349ed08b45daf2ff6114f116a3c231afdd48abe80608382c5dd  mdb-2898-202605290027.zip
```
