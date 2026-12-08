"""Compare eight gravity specifications on one station-grouped holdout."""

import argparse
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from fit_gravity import (
    ROOT,
    CompactODAssignmentLayout,
    FixedRoutingMeasurementOperator,
    GravityComponentSpecification,
    GravityEstimatorConfig,
    GravityExecutionPolicy,
    GravityFeatures,
    GravityLikelihood,
    GravityLikelihoodSpecification,
    GravityModelSpecification,
    GravityObjectiveProblem,
    GravityParameterLayout,
    GravityRegularization,
    GravityTermSpecification,
    MeasurementOperatorMetrics,
    build_response,
    estimate_gravity_model,
    measurement_links,
    measurement_mapping_fingerprint,
    metrics,
    prepare_fixed_routing,
    rows,
    write_rows,
)
from reassign_platforms import BEL_AIR, platform_assignment


MINIMUM_TRANSFER_SECONDS = 120
THETA = 1.0
HOLDOUT_SEED = 20260602
HOLDOUT_SIZE = 13
VARIANTS = ("origin-only", "factorized", "estimated-time", "fixed-time")
LIKELIHOODS = ("poisson", "negative_binomial")


def specification(variant, family, n):
    ridge = GravityRegularization("ridge", 1.0)
    terms = [
        GravityTermSpecification("production.level", "production", "global"),
        GravityTermSpecification(
            "production.station",
            "production",
            "origin",
            group_count=n,
            regularization=ridge,
        ),
    ]
    if variant != "origin-only":
        terms.append(
            GravityTermSpecification(
                "destination.station",
                "destination_attractiveness",
                "destination",
                group_count=n,
                regularization=ridge,
            )
        )
    journey = (
        GravityComponentSpecification("journey_time", "global", "positive")
        if variant == "estimated-time"
        else GravityComponentSpecification(
            "journey_time", "fixed", "fixed", fixed_value=0.08
        )
        if variant == "fixed-time"
        else GravityComponentSpecification("journey_time", "none", "fixed")
    )
    dispersion = (
        GravityComponentSpecification("dispersion", "global", "positive")
        if family == "negative_binomial"
        else GravityComponentSpecification("dispersion", "none", "fixed")
    )
    return GravityModelSpecification(
        model_name=f"{variant}_{family}",
        likelihood=GravityLikelihoodSpecification(family, calibration_mask="explicit"),
        components=(
            journey,
            dispersion,
            GravityComponentSpecification("transfer", "none", "fixed"),
        ),
        terms=tuple(terms),
        production_source="unit_exposure",
    )


def initial_values(layout):
    physical = np.zeros(layout.size)
    for block in layout.blocks:
        start = block.parameter_slice.start
        if block.names[0] == "beta_time":
            physical[start] = 0.08
        elif block.component == "dispersion":
            physical[start] = 100.0
        elif block.component == "production.level":
            physical[start] = np.log(3000.0)
    return layout.raw_from_physical(physical)


def platform_assignment_fingerprint(idm, inputs, blocked):
    fingerprint = sha256()
    fingerprint.update(str(idm.fingerprint).encode())
    fingerprint.update(np.asarray(inputs.base_link_cost).tobytes())
    fingerprint.update(blocked.tobytes())
    fingerprint.update(str(THETA).encode())
    return fingerprint.hexdigest()


def shared_assignment(prepared, count_rows):
    inputs, idm, stations, pairs, blocked, _, _ = platform_assignment(
        prepared / "gtfs", MINIMUM_TRANSFER_SECONDS
    )
    mapping = measurement_links(idm, count_rows)
    routing = prepare_fixed_routing(inputs=inputs, theta=THETA)
    matrix, journey, feasible = build_response(inputs, routing, mapping)
    active = tuple(np.flatnonzero(feasible).tolist())
    removed = tuple(np.flatnonzero(~feasible).tolist())
    inverse = np.full(len(pairs), -1)
    compact = tuple(range(len(active)))
    inverse[feasible] = compact
    layout = CompactODAssignmentLayout(
        len(pairs),
        active,
        removed,
        tuple(inverse.tolist()),
        active,
        compact,
        (1.0,) * len(active),
        (),
        (),
    )
    stop_index = {station: i for i, station in enumerate(stations)}
    origin, destination = np.array(
        [(stop_index[pairs[i][0]], stop_index[pairs[i][1]]) for i in active]
    ).T
    n = len(stations)
    zeros = np.zeros(len(active), dtype=int)
    features = GravityFeatures(
        canonical_od_index=np.array(active),
        origin_index=origin,
        destination_index=destination,
        departure_time_index=zeros,
        origin_time_group_index=origin,
        journey_time=journey,
        transfer_count=zeros,
        structural_feasible=np.ones(len(active), dtype=bool),
        origin_time_totals=None,
        destination_attractiveness=np.ones(len(active)),
        num_origins=n,
        num_destinations=n,
        num_departure_times=1,
        od_layout_fingerprint=layout.fingerprint,
    )
    nonzero = int(np.count_nonzero(matrix))
    operator = FixedRoutingMeasurementOperator(
        matrix=jnp.asarray(matrix),
        fixed_measurement_offset=jnp.zeros(len(count_rows)),
        representation="dense",
        num_active_od=len(active),
        num_free_od=len(active),
        num_measurements=len(count_rows),
        od_layout_fingerprint=layout.fingerprint,
        compact_layout_fingerprint=layout.fingerprint,
        assignment_fingerprint=platform_assignment_fingerprint(idm, inputs, blocked),
        graph_fingerprint=str(idm.fingerprint),
        mapping_fingerprint=measurement_mapping_fingerprint(mapping),
        theta=THETA,
        dtype=str(matrix.dtype),
        metrics=MeasurementOperatorMetrics(
            0.0,
            matrix.nbytes,
            matrix.nbytes,
            matrix.nbytes,
            nonzero,
            matrix.size,
            nonzero / matrix.size,
            n,
        ),
    )
    return stations, pairs, feasible, layout, features, operator


def station_holdout(count_rows):
    eligible = sorted({r["gtfs_parent_stop_id"] for r in count_rows} - {BEL_AIR})
    selected = set(
        np.random.default_rng(HOLDOUT_SEED)
        .choice(eligible, size=HOLDOUT_SIZE, replace=False)
        .tolist()
    )
    holdout = np.array([r["gtfs_parent_stop_id"] in selected for r in count_rows])
    if {r["line"] for r, held in zip(count_rows, holdout, strict=True) if held} != {
        r["line"] for r in count_rows
    }:
        raise ValueError("The fixed holdout does not cover every line.")
    return holdout, selected


def fit_one(
    variant,
    family,
    stations,
    pairs,
    feasible,
    layout,
    features,
    operator,
    count_rows,
    observed,
    holdout,
    bel_air,
    output,
):
    spec = specification(variant, family, len(stations))
    parameters = GravityParameterLayout(spec)
    problem = GravityObjectiveProblem(
        features=features,
        parameter_layout=parameters,
        operator=operator,
        observations=observed,
        likelihood=GravityLikelihood(family),
        rho=1.0,
        calibration_mask=~holdout,
    )
    optimizer = GravityEstimatorConfig(
        optimizer="scipy",
        maximum_iterations=10000,
        gradient_tolerance=1e-6,
        objective_tolerance=1e-15,
        optimizer_maxls=60,
    )
    raw = initial_values(parameters)
    iterations = 0
    for attempt in range(1, 4):
        result = estimate_gravity_model(
            problem=problem,
            compact_layout=layout,
            initial_raw_parameters=raw,
            config=optimizer,
            execution=GravityExecutionPolicy(gradient_strategy="adjoint"),
        )
        iterations += result.iterations
        if result.success:
            break
        raw = result.raw_parameters
        print(
            f"{spec.model_name}: attempt {attempt}, scaled gradient "
            f"{result.scaled_gradient_inf_norm:.3g}",
            flush=True,
        )
    modeled = result.predicted_measurements
    np.testing.assert_allclose(
        modeled,
        np.maximum(
            np.asarray(operator.matrix) @ result.free_od_demand, problem.mean_floor
        ),
        rtol=1e-10,
        atol=1e-7,
    )
    if result.calibration_measurements != int(np.count_nonzero(~holdout)):
        raise ValueError("The estimator did not use the selected calibration rows.")
    physical = dict(
        zip(result.parameter_names, result.physical_parameters.tolist(), strict=True)
    )
    size = next((v for k, v in physical.items() if "dispersion" in k), None)
    if family == "negative_binomial" and (size is None or size <= 0):
        raise ValueError(
            f"Could not recover negative-binomial size from {result.parameter_names}."
        )
    summary = dict(
        model=spec.model_name,
        success=result.success,
        status=result.status,
        message=result.message,
        iterations=iterations,
        scaled_gradient=result.scaled_gradient_inf_norm,
        parameter_count=parameters.size,
        objective=result.objective,
        beta_time=physical.get("beta_time", 0.08 if variant == "fixed-time" else 0.0),
        negative_binomial_size=size,
        od_total=float(result.full_od_demand.sum()),
        holdout=metrics(observed[holdout], modeled[holdout]),
        calibration=metrics(observed[~holdout], modeled[~holdout]),
        bel_air=metrics(observed[bel_air], modeled[bel_air]),
    )
    output.mkdir()
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    write_rows(
        output / "od_demand.csv",
        [
            dict(origin=o, destination=d, feasible=bool(ok), fitted_demand=q)
            for (o, d), ok, q in zip(
                pairs, feasible, result.full_od_demand, strict=True
            )
        ],
    )
    write_rows(
        output / "predicted_measurements.csv",
        [
            dict(
                row,
                sample=("holdout" if held else "calibration"),
                modeled_mean=y,
                residual=float(row["value"]) - y,
            )
            for row, held, y in zip(count_rows, holdout, modeled, strict=True)
        ],
    )
    write_rows(
        output / "parameters.csv",
        [
            dict(parameter=name, raw=raw, physical=physical[name])
            for name, raw in zip(
                result.parameter_names, result.raw_parameters, strict=True
            )
        ],
    )
    print(
        f"{spec.model_name}: {result.status} ({iterations} iterations), "
        f"holdout WAPE {summary['holdout']['wape']:.2%}",
        flush=True,
    )
    return summary, result.full_od_demand


@jax.enable_x64()
def campaign(prepared, output):
    count_rows = rows(prepared / "matched_daily_station_counts.csv")
    observed = np.array([float(r["value"]) for r in count_rows])
    holdout, selected = station_holdout(count_rows)
    bel_air = np.array([r["gtfs_parent_stop_id"] == BEL_AIR for r in count_rows])
    assert not np.any(holdout & bel_air)
    print(
        f"Holding out {holdout.sum()} count rows across {len(selected)} stations; "
        "Bel-Air stays in calibration and is reported separately.",
        flush=True,
    )
    stations, pairs, feasible, layout, features, operator = shared_assignment(
        prepared, count_rows
    )
    output.mkdir(parents=True)
    all_stations = {r["gtfs_parent_stop_id"]: r["stop_name"] for r in count_rows}
    write_rows(
        output / "station_split.csv",
        [
            dict(
                station=s,
                name=name,
                sample="holdout" if s in selected else "calibration",
                bel_air=(s == BEL_AIR),
            )
            for s, name in sorted(all_stations.items())
        ],
    )
    (output / "design.json").write_text(
        json.dumps(
            dict(
                routing_theta=THETA,
                minimum_transfer_seconds=MINIMUM_TRANSFER_SECONDS,
                assignment_fingerprint=operator.assignment_fingerprint,
                holdout_seed=HOLDOUT_SEED,
                feasible_pairs=int(feasible.sum()),
                held_out_stations=sorted(selected),
                held_out_rows=int(holdout.sum()),
                bel_air_in_calibration=True,
            ),
            indent=2,
        )
        + "\n"
    )
    demand = {}
    summaries = []
    for variant in VARIANTS:
        for family in LIKELIHOODS:
            name = f"{variant}_{family}"
            summary, demand[name] = fit_one(
                variant,
                family,
                stations,
                pairs,
                feasible,
                layout,
                features,
                operator,
                count_rows,
                observed,
                holdout,
                bel_air,
                output / name,
            )
            summaries.append(summary)
    write_rows(
        output / "comparison.csv",
        [
            dict(
                model=s["model"],
                status=s["status"],
                iterations=s["iterations"],
                beta_time=s["beta_time"],
                negative_binomial_size=s["negative_binomial_size"],
                od_total=s["od_total"],
                **{
                    f"{group}_{field}": value
                    for group in ("holdout", "calibration", "bel_air")
                    for field, value in s[group].items()
                },
            )
            for s in summaries
        ],
    )
    write_rows(
        output / "od_pairwise.csv",
        [
            dict(
                model_a=a,
                model_b=b,
                total_a=qa.sum(),
                total_b=qb.sum(),
                share_distance=0.5 * np.abs(qa / qa.sum() - qb / qb.sum()).sum(),
            )
            for (a, qa), (b, qb) in combinations(demand.items(), 2)
        ],
    )
    return all(s["success"] for s in summaries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-dir", type=Path, default=ROOT / "prepared_data")
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "fit_results" / "gravity-comparison"
    )
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("The output directory already exists.")
    raise SystemExit(0 if campaign(args.prepared_dir, args.output_dir) else 1)
