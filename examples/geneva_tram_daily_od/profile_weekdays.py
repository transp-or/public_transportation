"""Reproduce the five-day leave-one-day-out profile from the saved linear mapping."""

import argparse
from itertools import combinations
from pathlib import Path

import jax
import numpy as np

from fit_final import fit_point, write_fit_parameters, write_od
from fit_gravity import ROOT, metrics, write_rows
from prepare_weekday_mapping import DEFAULT_MAPPING, load_panel, write_json
from reassign_platforms import BEL_AIR


GRID = (0.35, 0.375, 0.4, 0.425, 0.45)
FIT_ORDER = (0.4, 0.425, 0.45, 0.375, 0.35)
FAMILIES = ("poisson", "negative_binomial")


def share_distance(a, b):
    return float(0.5 * np.abs(a / a.sum() - b / b.sum()).sum())


@jax.enable_x64()
def run(mapping, output):
    if output.exists():
        raise FileExistsError(output)
    panel = load_panel(mapping)
    dates = panel.manifest["dates"]
    daily_rows = panel.manifest["rows_per_day"]
    y = panel.observed
    output.mkdir(parents=True)
    write_json(
        output / "design.json",
        dict(
            dates=dates,
            coefficient_grid=GRID,
            rows_per_day=daily_rows,
            assignment_fingerprint=panel.manifest["assignment_fingerprint"],
            mapping_fingerprint=panel.manifest["mapping_fingerprint"],
        ),
    )
    score_rows, predictions, benchmark = [], [], []
    od_by_fit = {}
    at_bel_air = np.array([r["gtfs_parent_stop_id"] == BEL_AIR for r in panel.counts])
    for day in dates:
        held = panel.row_dates == day
        train = ~held
        if held.sum() != daily_rows:
            raise ValueError(f"Wrong number of measurements on {day}.")
        average = y[train].reshape(-1, daily_rows).mean(axis=0)
        benchmark.append(
            dict(
                day=day,
                observed=float(y[held].sum()),
                absolute_error=float(np.abs(y[held] - average).sum()),
                wape=metrics(y[held], average)["wape"],
            )
        )
        for family in FAMILIES:
            starts = {}
            for beta in FIT_ORDER:
                # Reuse only a neighboring solution from this fold, never
                # a fit that used the current holdout's counts.
                initial = (
                    starts[min(starts, key=lambda x: abs(x - beta))] if starts else None
                )
                fit, steps = fit_point(panel, family, beta, train, initial=initial)
                starts[beta] = fit.raw_parameters
                pred, demand = fit.predicted_measurements, fit.full_od_demand
                od_by_fit[day, family, beta] = demand
                score = metrics(y[held], pred[held])
                bel = held & at_bel_air
                record = dict(
                    day=day,
                    family=family,
                    coefficient=beta,
                    scaled_gradient=fit.scaled_gradient_inf_norm,
                    curvature_steps=steps,
                    training_objective=fit.objective,
                    holdout_rows=daily_rows,
                    observed=score["observed_total"],
                    modeled=score["modeled_total"],
                    absolute_error=float(np.abs(y[held] - pred[held]).sum()),
                    wape=score["wape"],
                    bel_air_wape=metrics(y[bel], pred[bel])["wape"],
                    daily_od=float(demand.sum()),
                )
                score_rows.append(record)
                folder = output / day / family / f"{beta:.3f}"
                folder.mkdir(parents=True)
                write_json(folder / "summary.json", record)
                write_od(folder / "od_demand.csv", panel, demand)
                write_fit_parameters(folder / "parameters.csv", fit)
                for k in np.flatnonzero(held):
                    row = panel.counts[k]
                    predictions.append(
                        dict(
                            day=day,
                            family=family,
                            coefficient=beta,
                            line=row["line"],
                            station=row["gtfs_parent_stop_id"],
                            name=row["stop_name"],
                            measurement_type=row["measurement_type"],
                            observed=y[k],
                            predicted=pred[k],
                        )
                    )
                print(
                    f"{day} {family} beta={beta:.3f}: holdout WAPE {score['wape']:.3%}",
                    flush=True,
                )
    pooled, winners, between_days, across_range = [], [], [], []
    for family in FAMILIES:
        first = [r for r in score_rows if r["family"] == family]
        by_day = {}
        for day in dates:
            best = min((r for r in first if r["day"] == day), key=lambda r: r["wape"])
            by_day[day] = best["coefficient"]
            winners.append(
                dict(
                    day=day,
                    family=family,
                    coefficient=best["coefficient"],
                    wape=best["wape"],
                )
            )
            across_range.append(
                dict(
                    day=day,
                    family=family,
                    share_distance=share_distance(
                        od_by_fit[day, family, GRID[0]],
                        od_by_fit[day, family, GRID[-1]],
                    ),
                )
            )
        for beta in GRID:
            subset = [r for r in first if r["coefficient"] == beta]
            pooled.append(
                dict(
                    family=family,
                    coefficient=beta,
                    pooled_wape=sum(r["absolute_error"] for r in subset)
                    / sum(r["observed"] for r in subset),
                    fold_wins=sum(w == beta for w in by_day.values()),
                )
            )
            for a, b in combinations(dates, 2):
                x, z = od_by_fit[a, family, beta], od_by_fit[b, family, beta]
                between_days.append(
                    dict(
                        family=family,
                        coefficient=beta,
                        day_a=a,
                        day_b=b,
                        daily_od_a=x.sum(),
                        daily_od_b=z.sum(),
                        share_distance=share_distance(x, z),
                    )
                )
    for filename, data in (
        ("fold_scores.csv", score_rows),
        ("out_of_fold_predictions.csv", predictions),
        ("pooled_scores.csv", pooled),
        ("fold_winners.csv", winners),
        ("count_average_benchmark.csv", benchmark),
        ("od_stability_across_folds.csv", between_days),
        ("od_sensitivity_within_fold.csv", across_range),
    ):
        write_rows(output / filename, data)
    print(
        f"Accepted {len(score_rows)} fits; pooled scores: {output / 'pooled_scores.csv'}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mapping-dir", type=Path, default=DEFAULT_MAPPING)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "fit_results" / "weekday-profile"
    )
    args = parser.parse_args()
    run(args.mapping_dir, args.output_dir)
