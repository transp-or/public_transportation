"""Fit typical-day Poisson OD demand to all five Geneva observation dates."""

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from compare_gravity_models import BEL_AIR, initial_values, specification
from fit_gravity import (
    ROOT,
    GravityEstimatorConfig,
    GravityExecutionPolicy,
    GravityLikelihood,
    GravityObjectiveProblem,
    GravityParameterLayout,
    estimate_gravity_model,
    metrics,
    rows,
    write_rows,
)
from prepare_weekday_mapping import DEFAULT_MAPPING, digest, load_panel, write_json
from public_transportation.inference.gravity.estimator import scaled_gradient_inf_norm
from public_transportation.inference.gravity.objective import (
    evaluate_gravity_objective,
    gravity_value_and_gradient_adjoint,
)
from public_transportation.inference.hierarchical_artifacts import package_revision


FINAL_BETA = 0.425
MEAN_FLOOR = 1e-9
DEFAULT_FIT = ROOT / "fit_results" / "final-five-day"
CONFIG = GravityEstimatorConfig(
    optimizer="scipy",
    maximum_iterations=10000,
    gradient_tolerance=1e-6,
    objective_tolerance=1e-15,
    optimizer_maxls=60,
)
EXECUTION = GravityExecutionPolicy(gradient_strategy="adjoint")


def fixed_time_layout(panel, family, beta):
    model = specification("fixed-time", family, panel.features.num_origins)
    return GravityParameterLayout(
        replace(
            model,
            components=tuple(
                replace(c, fixed_value=beta) if c.name == "journey_time" else c
                for c in model.components
            ),
        )
    )


def fit_point(panel, family, beta, mask, initial=None):
    parameters = fixed_time_layout(panel, family, beta)
    problem = GravityObjectiveProblem(
        features=panel.features,
        parameter_layout=parameters,
        operator=panel.operator,
        observations=panel.observed,
        likelihood=GravityLikelihood(family),
        rho=1.0,
        mean_floor=MEAN_FLOOR,
        calibration_mask=mask,
    )
    raw = initial_values(parameters) if initial is None else initial
    result = estimate_gravity_model(
        problem=problem,
        compact_layout=panel.layout,
        initial_raw_parameters=raw,
        config=CONFIG,
        execution=EXECUTION,
    )
    curvature_steps = 0
    if not result.success:
        # Permit a small decreasing Newton correction without relaxing the
        # package's gradient test or changing the scientific objective.
        raw = jnp.asarray(result.raw_parameters)
        evaluate = jax.jit(
            lambda x: gravity_value_and_gradient_adjoint(x, problem=problem)
        )
        hessian_at = jax.jit(
            jax.hessian(
                lambda x: evaluate_gravity_objective(x, problem=problem).objective
            )
        )
        ev, g = evaluate(raw)
        for _ in range(4):
            h = np.asarray(hessian_at(raw))
            h = (h + h.T) / 2
            try:
                np.linalg.cholesky(h)
            except np.linalg.LinAlgError:
                break
            step = -np.linalg.solve(h, np.asarray(g))
            for half in range(12):
                trial = raw + 0.5**half * step
                ev_next, g_next = evaluate(trial)
                if (
                    np.isfinite(float(ev_next.objective))
                    and ev_next.objective < ev.objective
                ):
                    break
            else:
                break
            raw, ev, g = trial, ev_next, g_next
            curvature_steps += 1
            if (
                scaled_gradient_inf_norm(raw, g, ev.objective)
                <= CONFIG.gradient_tolerance
            ):
                result = estimate_gravity_model(
                    problem=problem,
                    compact_layout=panel.layout,
                    initial_raw_parameters=raw,
                    config=CONFIG,
                    execution=EXECUTION,
                )
                break
    if not result.success:
        raise RuntimeError(
            f"{family} beta={beta}: the fit did not pass the unchanged convergence criterion "
            f"(scaled gradient {result.scaled_gradient_inf_norm:.6g})."
        )
    if result.calibration_measurements != int(np.count_nonzero(mask)):
        raise ValueError("The fit did not use the intended calibration rows.")
    np.testing.assert_allclose(
        result.predicted_measurements,
        np.maximum(
            np.asarray(panel.operator.matrix) @ result.free_od_demand,
            problem.mean_floor,
        ),
        rtol=1e-10,
        atol=1e-7,
    )
    return result, curvature_steps


def write_fit_parameters(path, result):
    write_rows(
        path,
        [
            dict(parameter=k, raw=x, physical=z)
            for k, x, z in zip(
                result.parameter_names,
                result.raw_parameters,
                result.physical_parameters,
                strict=True,
            )
        ],
    )


def write_od(path, panel, demand):
    write_rows(
        path,
        [
            dict(row, daily_journeys=q)
            for row, q in zip(panel.od_index, demand, strict=True)
        ],
    )


def _fit_json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Unsupported fit value: {type(value).__name__}")


@jax.enable_x64()
def run(mapping, output, start_from=None):
    if output.exists():
        raise FileExistsError(output)
    panel = load_panel(mapping)
    initial = None
    if start_from is not None:
        saved = rows(start_from)
        if (
            tuple(r["parameter"] for r in saved)
            != fixed_time_layout(panel, "poisson", FINAL_BETA).names
        ):
            raise ValueError("Warm-start parameters do not have the expected order.")
        initial = np.array([float(r["raw"]) for r in saved])
    mask = np.ones(len(panel.counts), dtype=bool)
    result, steps = fit_point(panel, "poisson", FINAL_BETA, mask, initial=initial)
    pred, od = result.predicted_measurements, result.full_od_demand
    dates = panel.manifest["dates"]
    daily_rows = panel.manifest["rows_per_day"]
    np.testing.assert_allclose(
        pred.reshape(len(dates), daily_rows),
        np.tile(pred[:daily_rows], (len(dates), 1)),
        rtol=1e-12,
        atol=1e-8,
    )
    by_day = [
        dict(
            day=d,
            **metrics(panel.observed[panel.row_dates == d], pred[panel.row_dates == d]),
        )
        for d in dates
    ]
    at_bel = np.array([r["gtfs_parent_stop_id"] == BEL_AIR for r in panel.counts])
    best = np.argsort(-od)[:10]
    top = [
        dict(
            origin=panel.od_index[i]["origin_name"],
            destination=panel.od_index[i]["destination_name"],
            daily_journeys=float(od[i]),
        )
        for i in best
    ]
    departures, arrivals, names = {}, {}, {}
    for row, q in zip(panel.od_index, od, strict=True):
        origin, destination = row["origin"], row["destination"]
        departures[origin] = departures.get(origin, 0.0) + float(q)
        arrivals[destination] = arrivals.get(destination, 0.0) + float(q)
        names[origin] = row["origin_name"]
        names[destination] = row["destination_name"]
    np.testing.assert_allclose(
        [sum(departures.values()), sum(arrivals.values())], od.sum()
    )
    summary = dict(
        status=result.status,
        success=result.success,
        scaled_gradient=result.scaled_gradient_inf_norm,
        gradient_tolerance=CONFIG.gradient_tolerance,
        curvature_steps=steps,
        likelihood="poisson",
        fixed_beta_time=FINAL_BETA,
        training_dates=dates,
        holdout_rows=0,
        assignment_fingerprint=panel.manifest["assignment_fingerprint"],
        routing_theta=panel.manifest["routing_theta"],
        minimum_transfer_seconds=panel.manifest["minimum_transfer_seconds"],
        daily_od_total=float(od.sum()),
        feasible_od_pairs=int(panel.operator.num_free_od),
        count_fit=metrics(panel.observed, pred),
        bel_air=metrics(panel.observed[at_bel], pred[at_bel]),
        top_directed_od_pairs=top,
    )
    output.mkdir(parents=True)
    write_json(output / "summary.json", summary)
    write_rows(output / "count_fit_by_day.csv", by_day)
    write_od(output / "od_demand.csv", panel, od)
    write_fit_parameters(output / "parameters.csv", result)
    write_rows(
        output / "predicted_counts.csv",
        [
            dict(row, modeled_mean=mu, residual=y - mu)
            for row, y, mu in zip(panel.counts, panel.observed, pred, strict=True)
        ],
    )
    write_rows(
        output / "od_marginals.csv",
        [
            dict(
                station=k,
                name=names[k],
                daily_departures=departures.get(k, 0.0),
                daily_arrivals=arrivals.get(k, 0.0),
            )
            for k in sorted(names)
        ],
    )
    # Persist the actual estimator result for report and viewer generation.
    (output / "fit_result.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "mapping_manifest_sha256": digest(mapping / "manifest.json"),
                "package_revision": package_revision(),
                "result": asdict(result),
            },
            default=_fit_json_value,
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        f"Converged: {od.sum():,.0f} journeys/day; calibration WAPE {summary['count_fit']['wape']:.2%}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mapping-dir", type=Path, default=DEFAULT_MAPPING)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_FIT)
    parser.add_argument(
        "--start-from", type=Path, help="optional CSV of initial parameters"
    )
    args = parser.parse_args()
    run(args.mapping_dir, args.output_dir, args.start_from)
