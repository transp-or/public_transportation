"""Fit daily OD demand to the Geneva tram station-line passenger counts."""

import argparse
import csv
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve_triangular

from public_transportation.assignment.assign import prepare_assignment
from public_transportation.assignment.config import AssignmentConfig
from public_transportation.assignment.graph_sentinels import (
    LINK_TYPE_ACCESS,
    LINK_TYPE_DWELL,
    LINK_TYPE_EGRESS,
    LINK_TYPE_RIDE,
    LINK_TYPE_TRANSFER,
)
from public_transportation.assignment.id_manager import AssignmentIDManager
from public_transportation.domain.demand import ODDemand, ODRecord
from public_transportation.domain.line import Line
from public_transportation.domain.metadata import Metadata
from public_transportation.domain.scenario import Scenario
from public_transportation.domain.stop import Stop
from public_transportation.domain.stop_time import StopTime
from public_transportation.domain.time_bin import TimeBin
from public_transportation.domain.time_of_day import TimeOfDay
from public_transportation.domain.timetable import Timetable
from public_transportation.domain.trip import Trip
from public_transportation.inference.assignment_adapter import (
    assign_link_flow_fixed_routing,
    build_assignment_inputs,
    prepare_fixed_routing,
)
from public_transportation.inference.compact_od_assignment_layout import (
    CompactODAssignmentLayout,
)
from public_transportation.inference.fixed_routing_measurement_operator import (
    FixedRoutingMeasurementOperator,
    MeasurementOperatorMetrics,
    measurement_mapping_fingerprint,
)
from public_transportation.inference.gravity import (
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
    estimate_gravity_model,
)
from public_transportation.inference.gravity.validation import (
    build_gravity_adequacy_report,
)
from public_transportation.measurement.mapping.spec import AggregationSpec


ROOT = Path(__file__).resolve().parent
DAY = "service_day"
THETA = 5.0
DISPERSION = 100.0


def rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_rows(path, records):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(records[0]), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(records)


def seconds(value):
    h, m, s = map(int, value.split(":"))
    return h * 3600 + m * 60 + s


def build_scenario(gtfs):
    routes = {r["route_id"]: r["route_short_name"] for r in rows(gtfs / "routes.txt")}
    stops = {s["stop_id"]: s for s in rows(gtfs / "stops.txt")}
    trip_list = [
        Trip(t["trip_id"], routes[t["route_id"]]) for t in rows(gtfs / "trips.txt")
    ]
    events = []
    parents = set()
    current = None
    previous_departure = -1
    adjusted_events = 0
    for r in rows(gtfs / "stop_times.txt"):
        if r["pickup_type"] != "0" or r["drop_off_type"] != "0":
            raise ValueError(
                "This example assumes unrestricted boarding and alighting."
            )
        trip = r["trip_id"]
        if trip != current:
            current, previous_departure = trip, -1
        stop = stops[r["stop_id"]]["parent_station"]
        parents.add(stop)
        # The package graph requires positive dwell and ride times.
        scheduled_arrival = seconds(r["arrival_time"])
        scheduled_departure = seconds(r["departure_time"])
        arrival = max(scheduled_arrival, previous_departure + 1)
        departure = max(scheduled_departure, arrival + 1)
        adjusted_events += (arrival, departure) != (
            scheduled_arrival,
            scheduled_departure,
        )
        events.append(StopTime(trip, stop, int(r["stop_sequence"]), arrival, departure))
        previous_departure = departure
    station_ids = sorted(parents)
    stations = [
        Stop(
            stop_id=s,
            name=stops[s]["stop_name"],
            lat=float(stops[s]["stop_lat"]),
            lon=float(stops[s]["stop_lon"]),
        )
        for s in station_ids
    ]
    pairs = [(o, d) for o in station_ids for d in station_ids if o != d]
    scenario = Scenario(
        metadata=Metadata(
            title="Geneva tram daily calibration", timezone="Europe/Zurich"
        ),
        stops=stations,
        lines=[Line(line) for line in sorted(set(routes.values()))],
        time_bins=[
            TimeBin(
                DAY,
                TimeOfDay(0),
                TimeOfDay(max(r.departure.seconds_from_midnight for r in events) + 1),
            )
        ],
        timetable=Timetable(trip_list, events),
        demand=ODDemand([ODRecord(o, d, DAY, 1.0) for o, d in pairs]),
    )
    return scenario, station_ids, pairs, adjusted_events


def measurement_links(idm, count_rows):
    """Map transfers on both sides, excluding through-passengers on dwell links."""
    index = {
        (r["line"], r["gtfs_parent_stop_id"], r["measurement_type"]): i
        for i, r in enumerate(count_rows)
    }
    links, measurements = [], []
    for kind, node_ids in (("boarding", idm.link_head), ("alighting", idm.link_tail)):
        boundary = LINK_TYPE_ACCESS if kind == "boarding" else LINK_TYPE_EGRESS
        active = np.flatnonzero(
            (idm.link_type == boundary) | (idm.link_type == LINK_TYPE_TRANSFER)
        )
        for edge in active:
            node = node_ids[edge]
            key = (
                str(idm.trip_line_ref[idm.node_trip_index[node]]),
                str(idm.stop_id[idm.node_stop_index[node]]),
                kind,
            )
            links.append(edge)
            measurements.append(index[key])
    return AggregationSpec(
        len(count_rows),
        np.array(measurements, dtype=np.int32),
        np.array(links, dtype=np.int32),
    )


def build_response(inputs, routing, mapping):
    """Propagate unit origin flows in batches, using the package's fixed probabilities."""
    graph = inputs.graph
    rank = np.argsort(np.asarray(graph.topo_order))
    tail = rank[np.asarray(graph.tail)]
    head = rank[np.asarray(graph.head)]
    if np.any(tail >= head):
        raise ValueError("Expected an acyclic time-expanded graph.")
    link_type = np.asarray(graph.link_type)
    duration = np.where(
        np.isin(link_type, [LINK_TYPE_RIDE, LINK_TYPE_DWELL, LINK_TYPE_TRANSFER]),
        np.asarray(graph.travel_time, dtype=np.float64),
        0.0,
    )
    m = mapping.num_measurements
    origin = rank[np.asarray(inputs.od_origin_node)]
    response = np.zeros((m, len(origin)))
    journey = np.zeros(len(origin))
    delivered = np.zeros(len(origin))
    # The package loader respects the effective mask independently of the
    # probability vector, whose numerical clamp can leave tiny placeholders.
    all_probs = np.where(
        np.asarray(routing.effective_group_link_mask),
        np.asarray(routing.group_link_probability),
        0,
    )
    for i, (indices, mask, destination) in enumerate(
        zip(
            np.asarray(inputs.group_od_index_padded),
            np.asarray(inputs.group_od_mask),
            np.asarray(inputs.group_dest_node),
            strict=True,
        )
    ):
        cols = indices[mask]
        probs = all_probs[i].astype(np.float64)
        used = np.flatnonzero(probs > 0)
        transition = sparse.csr_matrix(
            (-probs[used], (head[used], tail[used])),
            shape=(graph.num_nodes, graph.num_nodes),
        )
        rhs = np.zeros((graph.num_nodes, len(cols)))
        rhs[origin[cols], np.arange(len(cols))] = 1.0
        mass = spsolve_triangular(transition, rhs, lower=True, unit_diagonal=True)
        links = mapping.link_index
        aggregate = sparse.csr_matrix(
            (probs[links], (mapping.measurement_index, tail[links])),
            shape=(m, graph.num_nodes),
        )
        response[:, cols] = aggregate @ mass
        journey[cols] = (
            np.bincount(tail, weights=probs * duration, minlength=graph.num_nodes)
            @ mass
        )
        delivered[cols] = mass[rank[destination]]
        if (i + 1) % 10 == 0 or i + 1 == len(all_probs):
            print(f"Built {i + 1}/{len(all_probs)} destination groups", flush=True)
    feasible = delivered > 0.5
    np.testing.assert_allclose(delivered, feasible.astype(float), atol=3e-5, rtol=0)
    return response[:, feasible], journey[feasible], feasible


def metrics(observed, predicted):
    residual = observed - predicted
    return dict(
        rows=len(observed),
        observed_total=float(observed.sum()),
        modeled_total=float(predicted.sum()),
        mean_residual=float(residual.mean()),
        mae=float(np.abs(residual).mean()),
        rmse=float(np.sqrt(np.mean(residual**2))),
        wape=float(np.abs(residual).sum() / observed.sum()),
    )


@jax.enable_x64()
def fit(prepared, output, routing_theta, maximum_iterations, minimum_transfer_seconds):
    count_rows = rows(prepared / "matched_daily_station_counts.csv")
    observations = np.array([float(r["value"]) for r in count_rows])
    scenario, stations, pairs, adjusted = build_scenario(prepared / "gtfs")
    config = AssignmentConfig(max_access_deviation_min=0, max_transfer_wait_min=15)
    artifacts = prepare_assignment(scenario=scenario, config=config)
    idm = AssignmentIDManager.build(scenario=scenario, graph=artifacts.graph)
    inputs = build_assignment_inputs(artifacts=artifacts)
    spec = measurement_links(idm, count_rows)
    transfer_links = idm.link_type == LINK_TYPE_TRANSFER
    elapsed = idm.node_time_s[idm.link_head] - idm.node_time_s[idm.link_tail]
    blocked = transfer_links & (elapsed < minimum_transfer_seconds)
    assignment_fingerprint = str(idm.fingerprint)
    if minimum_transfer_seconds:
        inputs = replace(
            inputs,
            group_link_mask=inputs.group_link_mask & jnp.asarray(~blocked)[None, :],
        )
        assignment_fingerprint = sha256(
            f"{assignment_fingerprint}:minimum_transfer_seconds={minimum_transfer_seconds}".encode()
        ).hexdigest()
    print(
        f"Preparing fixed routing: {inputs.graph.num_nodes:,} nodes, "
        f"{inputs.graph.num_links:,} links",
        flush=True,
    )
    routing = prepare_fixed_routing(inputs=inputs, theta=routing_theta)
    matrix, travel_time, feasible = build_response(inputs, routing, spec)
    active = tuple(np.flatnonzero(feasible).tolist())
    removed = tuple(np.flatnonzero(~feasible).tolist())
    compact = tuple(range(len(active)))
    full_to_compact = np.full(len(pairs), -1)
    full_to_compact[feasible] = compact
    layout = CompactODAssignmentLayout(
        len(pairs),
        active,
        removed,
        tuple(full_to_compact.tolist()),
        active,
        compact,
        (1.0,) * len(active),
        (),
        (),
    )
    indices = {s: i for i, s in enumerate(stations)}
    origin, destination = np.array(
        [(indices[pairs[i][0]], indices[pairs[i][1]]) for i in active]
    ).T
    n = len(stations)
    features = GravityFeatures(
        canonical_od_index=np.array(active),
        origin_index=origin,
        destination_index=destination,
        departure_time_index=np.zeros(len(active), dtype=int),
        origin_time_group_index=origin,
        journey_time=travel_time,
        transfer_count=np.zeros(len(active), dtype=int),
        structural_feasible=np.ones(len(active), dtype=bool),
        origin_time_totals=np.full(n, 3000.0),
        destination_attractiveness=np.ones(len(active)),
        num_origins=n,
        num_destinations=n,
        num_departure_times=1,
        od_layout_fingerprint=layout.fingerprint,
    )
    nnz = int(np.count_nonzero(matrix))
    operator = FixedRoutingMeasurementOperator(
        matrix=jnp.asarray(matrix),
        fixed_measurement_offset=jnp.zeros(len(count_rows)),
        representation="dense",
        num_active_od=len(active),
        num_free_od=len(active),
        num_measurements=len(count_rows),
        od_layout_fingerprint=layout.fingerprint,
        compact_layout_fingerprint=layout.fingerprint,
        assignment_fingerprint=assignment_fingerprint,
        graph_fingerprint=str(idm.fingerprint),
        mapping_fingerprint=measurement_mapping_fingerprint(spec),
        theta=routing_theta,
        dtype=str(matrix.dtype),
        metrics=MeasurementOperatorMetrics(
            0.0,
            matrix.nbytes,
            matrix.nbytes,
            matrix.nbytes,
            nnz,
            matrix.size,
            nnz / matrix.size,
            n,
        ),
    )
    ridge = GravityRegularization("ridge", 1.0)
    specification = GravityModelSpecification(
        model_name="daily_tram_gravity",
        likelihood=GravityLikelihoodSpecification("negative_binomial"),
        components=(
            GravityComponentSpecification(
                "journey_time", "fixed", "fixed", fixed_value=0.08
            ),
            GravityComponentSpecification("transfer", "none", "fixed"),
            GravityComponentSpecification(
                "dispersion", "fixed", "fixed", fixed_value=DISPERSION
            ),
        ),
        terms=(
            GravityTermSpecification("production.level", "production", "global"),
            GravityTermSpecification(
                "production.station",
                "production",
                "origin",
                group_count=n,
                regularization=ridge,
            ),
            GravityTermSpecification(
                "destination.station",
                "destination_attractiveness",
                "destination",
                group_count=n,
                regularization=ridge,
            ),
        ),
    )
    parameters = GravityParameterLayout(specification)
    problem = GravityObjectiveProblem(
        features=features,
        parameter_layout=parameters,
        operator=operator,
        observations=observations,
        likelihood=GravityLikelihood.NEGATIVE_BINOMIAL,
        rho=1.0,
    )
    print(
        f"Fitting {len(active):,} feasible OD pairs to {len(count_rows)} observations",
        flush=True,
    )
    result = estimate_gravity_model(
        problem=problem,
        compact_layout=layout,
        initial_raw_parameters=np.zeros(parameters.size),
        config=GravityEstimatorConfig(
            optimizer="scipy",
            maximum_iterations=maximum_iterations,
            gradient_tolerance=1e-6,
            objective_tolerance=1e-13,
        ),
        execution=GravityExecutionPolicy(gradient_strategy="adjoint"),
    )

    print(
        f"Optimizer: {result.status} after {result.iterations} iterations; "
        "reassigning fitted OD demand",
        flush=True,
    )
    predicted = result.predicted_measurements
    flow = np.asarray(
        assign_link_flow_fixed_routing(
            inputs=inputs, routing=routing, f=jnp.asarray(result.full_od_demand)
        )
    )
    assigned = np.bincount(
        spec.measurement_index, weights=flow[spec.link_index], minlength=len(count_rows)
    )
    np.testing.assert_array_equal(flow[blocked], 0.0)
    assigned_transfers = np.bincount(
        spec.measurement_index,
        weights=flow[spec.link_index] * transfer_links[spec.link_index],
        minlength=len(count_rows),
    )
    np.testing.assert_allclose(
        assigned, matrix @ result.free_od_demand, atol=0.005, rtol=1e-5
    )
    np.testing.assert_allclose(
        predicted, np.maximum(assigned, problem.mean_floor), atol=0.005, rtol=1e-5
    )
    output.mkdir(parents=True)
    write_rows(
        output / "predicted_measurements.csv",
        [
            dict(
                row,
                modeled_mean=mean,
                assigned_flow=events,
                residual=y - mean,
                transfer_flow=transfers,
                start_or_end_flow=events - transfers,
            )
            for row, y, mean, events, transfers in zip(
                count_rows,
                observations,
                predicted,
                assigned,
                assigned_transfers,
                strict=True,
            )
        ],
    )
    write_rows(
        output / "od_demand.csv",
        [
            dict(origin=o, destination=d, feasible=bool(ok), fitted_demand=value)
            for (o, d), ok, value in zip(
                pairs, feasible, result.full_od_demand, strict=True
            )
        ],
    )
    write_rows(
        output / "parameters.csv",
        [
            dict(parameter=name, raw=value)
            for name, value in zip(
                result.parameter_names, result.raw_parameters, strict=True
            )
        ],
    )
    grouped = {}
    for field in ("line", "measurement_type"):
        for value in sorted({r[field] for r in count_rows}):
            selected = [i for i, r in enumerate(count_rows) if r[field] == value]
            grouped[f"{field}:{value}"] = metrics(
                observations[selected], predicted[selected]
            )
    adequacy = build_gravity_adequacy_report(
        observations=observations,
        modeled=predicted,
        likelihood="negative_binomial",
        dispersion=DISPERSION,
    )
    summary = dict(
        routing_theta=routing_theta,
        minimum_transfer_seconds=minimum_transfer_seconds,
        blocked_transfer_links=int(np.count_nonzero(blocked)),
        total_transfers=float(flow[transfer_links].sum()),
        od_parameter_count=parameters.size,
        gradient_tolerance=1e-6,
        success=result.success,
        status=result.status,
        message=result.message,
        iterations=result.iterations,
        scaled_gradient=result.scaled_gradient_inf_norm,
        objective=result.objective,
        overall=metrics(observations, predicted),
        grouped=grouped,
        od_journeys=float(result.full_od_demand.sum()),
        feasible_pairs=len(active),
        adjusted_timetable_events=adjusted,
        nb_deviance=adequacy.negative_binomial_deviance,
        assignment_closure_max_abs=float(
            np.max(np.abs(assigned - matrix @ result.free_od_demand))
        ),
    )
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(summary, indent=2), flush=True)
    return result.success


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-dir", type=Path, default=ROOT / "prepared_data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "fit_results")
    parser.add_argument("--routing-theta", type=float, default=THETA)
    parser.add_argument("--maximum-iterations", type=int, default=700)
    parser.add_argument("--minimum-transfer-seconds", type=int, default=0)
    args = parser.parse_args()
    if args.minimum_transfer_seconds < 0:
        parser.error("--minimum-transfer-seconds must be non-negative")
    if args.output_dir.exists():
        parser.error(f"output already exists: {args.output_dir}")
    raise SystemExit(
        0
        if fit(
            args.prepared_dir,
            args.output_dir,
            args.routing_theta,
            args.maximum_iterations,
            args.minimum_transfer_seconds,
        )
        else 1
    )
