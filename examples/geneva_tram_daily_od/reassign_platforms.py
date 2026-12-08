"""Compare station-hub walking costs with the saved two-minute fit, without refitting."""

import argparse
from collections import defaultdict
from dataclasses import replace
import json
from math import cos, hypot, radians
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve_triangular

from fit_gravity import (
    LINK_TYPE_ACCESS,
    LINK_TYPE_EGRESS,
    LINK_TYPE_TRANSFER,
    ROOT,
    AssignmentConfig,
    AssignmentIDManager,
    build_assignment_inputs,
    build_scenario,
    measurement_links,
    metrics,
    prepare_assignment,
    prepare_fixed_routing,
    rows,
    write_rows,
)
from public_transportation.assignment.graph_sentinels import (
    NODE_KIND_EVENT_ARR,
    NODE_KIND_EVENT_DEP,
)


BEL_AIR = "Parent8587387"


def public_platform_geometry(gtfs, scenario, idm):
    """Recover the original platform of each timetable event from the GTFS."""
    stops = {r["stop_id"]: r for r in rows(gtfs / "stops.txt")}
    by_station = defaultdict(set)
    event_platform = {}
    for event, raw in zip(
        scenario.timetable.stop_times, rows(gtfs / "stop_times.txt"), strict=True
    ):
        platform = raw["stop_id"]
        station = stops[platform]["parent_station"]
        if (
            event.trip_id != raw["trip_id"]
            or event.sequence != int(raw["stop_sequence"])
            or event.stop_id != station
        ):
            raise ValueError("GTFS platform lookup is out of order.")
        by_station[station].add(platform)
        for kind, time in (
            (NODE_KIND_EVENT_ARR, event.arrival),
            (NODE_KIND_EVENT_DEP, event.departure),
        ):
            key = (kind, event.trip_id, station, time.seconds_from_midnight)
            if key in event_platform:
                raise ValueError(f"Ambiguous GTFS platform for event: {key}")
            event_platform[key] = platform

    def point(platform):
        r = stops[platform]
        return float(r["stop_lat"]), float(r["stop_lon"])

    distance = {}
    for platforms in by_station.values():
        coordinates = np.array([point(p) for p in sorted(platforms)])
        center_lat, center_lon = coordinates.mean(axis=0)
        lon_scale = cos(radians(center_lat))
        for platform in platforms:
            lat, lon = point(platform)
            distance[platform] = 111_195.0 * hypot(
                lat - center_lat, (lon - center_lon) * lon_scale
            )

    platforms = np.full(idm.num_nodes, "", dtype=object)
    event_nodes = np.flatnonzero(
        np.isin(idm.node_kind, [NODE_KIND_EVENT_ARR, NODE_KIND_EVENT_DEP])
    )
    for node in event_nodes:
        platforms[node] = event_platform[
            int(idm.node_kind[node]),
            str(idm.trip_id[idm.node_trip_index[node]]),
            str(idm.stop_id[idm.node_stop_index[node]]),
            int(idm.node_time_s[node]),
        ]
    return platforms, distance


def load_fixed_demand(inputs, routing, demand):
    """Load the package probabilities on the DAG, with an exact link mask."""
    graph = inputs.graph
    rank = np.argsort(np.asarray(graph.topo_order))
    tail, head = rank[np.asarray(graph.tail)], rank[np.asarray(graph.head)]
    if np.any(tail >= head):
        raise ValueError("The timetable graph must be acyclic.")
    origin = rank[np.asarray(inputs.od_origin_node)]
    masks = np.asarray(routing.effective_group_link_mask)
    probabilities = np.asarray(routing.group_link_probability)
    flow = np.zeros(graph.num_links)
    delivered = 0.0
    for i, (indices, valid, destination) in enumerate(
        zip(
            np.asarray(inputs.group_od_index_padded),
            np.asarray(inputs.group_od_mask),
            np.asarray(inputs.group_dest_node),
            strict=True,
        )
    ):
        cols = indices[valid]
        p = np.where(masks[i], probabilities[i], 0.0).astype(float)
        used = np.flatnonzero(p)
        graph_matrix = sparse.csr_matrix(
            (-p[used], (head[used], tail[used])),
            shape=(graph.num_nodes, graph.num_nodes),
        )
        injection = np.bincount(
            origin[cols], weights=demand[cols], minlength=graph.num_nodes
        )
        mass = spsolve_triangular(
            graph_matrix, injection, lower=True, unit_diagonal=True
        )
        flow += mass[tail] * p
        arrived = mass[rank[destination]]
        # The route probabilities use float32; the diagnostic loading uses float64.
        np.testing.assert_allclose(arrived, demand[cols].sum(), rtol=3e-5, atol=1e-6)
        delivered += float(arrived)
    return flow, delivered


def platform_assignment(gtfs, minimum_transfer_seconds):
    scenario, stations, pairs, _ = build_scenario(gtfs)
    config = AssignmentConfig(max_access_deviation_min=0, max_transfer_wait_min=15)
    artifacts = prepare_assignment(scenario=scenario, config=config)
    idm = AssignmentIDManager.build(scenario=scenario, graph=artifacts.graph)
    inputs = build_assignment_inputs(artifacts=artifacts)
    platform, distance = public_platform_geometry(gtfs, scenario, idm)
    transfer = idm.link_type == LINK_TYPE_TRANSFER
    elapsed = idm.node_time_s[idm.link_head] - idm.node_time_s[idm.link_tail]
    blocked = transfer & (elapsed < minimum_transfer_seconds)
    tails, heads = platform[idm.link_tail], platform[idm.link_head]
    cross = transfer & (tails != heads)
    walk = np.zeros(idm.num_links)
    for k in np.flatnonzero(cross & ~blocked):
        walk[k] = (distance[tails[k]] + distance[heads[k]]) / (
            60 * config.walking_speed_m_per_s
        )

    # Each explicit transfer edge already identifies an arrival/departure pair.
    # Price the two hub legs on that edge; keep station OD endpoints and
    # the original eligible connection set.
    change = cross & ~blocked
    cost = np.asarray(inputs.base_link_cost).copy()
    cost[change] = config.beta_walk * walk[change] + config.beta_transfer * np.maximum(
        0.0, elapsed[change] / 60 - walk[change]
    )
    inputs = replace(
        inputs,
        base_link_cost=jnp.asarray(cost),
        group_link_mask=inputs.group_link_mask & jnp.asarray(~blocked)[None, :],
    )
    print(
        f"Pricing walking on {change.sum():,} eligible cross-platform connections",
        flush=True,
    )
    return inputs, idm, stations, pairs, blocked, cross, config


@jax.enable_x64()
def reassign(prepared, saved, output):
    baseline = json.loads((saved / "summary.json").read_text())
    if not baseline["success"] or baseline["minimum_transfer_seconds"] != 120:
        raise ValueError("Use a converged fit with a 120-second transfer minimum.")
    count_rows = rows(saved / "predicted_measurements.csv")
    od = rows(saved / "od_demand.csv")
    inputs, idm, _, pairs, blocked, cross, config = platform_assignment(
        prepared / "gtfs", baseline["minimum_transfer_seconds"]
    )
    if pairs != [(r["origin"], r["destination"]) for r in od]:
        raise ValueError("The fitted OD order does not match the timetable.")
    if np.count_nonzero(blocked) != baseline["blocked_transfer_links"]:
        raise ValueError("The transfer availability mask differs from the saved fit.")
    demand = np.array([float(r["fitted_demand"]) for r in od])
    transfer = idm.link_type == LINK_TYPE_TRANSFER
    routing = prepare_fixed_routing(inputs=inputs, theta=baseline["routing_theta"])
    flow, delivered = load_fixed_demand(inputs, routing, demand)
    np.testing.assert_array_equal(flow[blocked], 0.0)
    np.testing.assert_allclose(
        [flow[idm.link_type == k].sum() for k in (LINK_TYPE_ACCESS, LINK_TYPE_EGRESS)],
        demand.sum(),
        rtol=3e-5,
    )
    mapping = measurement_links(idm, count_rows)
    links = mapping.link_index

    def aggregate(weights):
        return np.bincount(
            mapping.measurement_index, weights=weights[links], minlength=len(count_rows)
        )

    observed = np.array([float(r["value"]) for r in count_rows])
    baseline_mean = np.array([float(r["modeled_mean"]) for r in count_rows])
    baseline_transfers = np.array([float(r["transfer_flow"]) for r in count_rows])
    events = aggregate(flow)
    transfers = aggregate(flow * transfer)
    mean = np.maximum(events, 1e-9)
    boarding = np.array([r["measurement_type"] == "boarding" for r in count_rows])
    np.testing.assert_allclose(
        transfers[boarding].sum(), flow[transfer].sum(), rtol=1e-10
    )
    bel_air = np.array([r["gtfs_parent_stop_id"] == BEL_AIR for r in count_rows])
    comparisons = {}
    for label, mask in (
        ("network", np.ones(len(count_rows), dtype=bool)),
        ("Bel-Air", bel_air),
        ("outside Bel-Air", ~bel_air),
        *(
            (f"line {line}", np.array([r["line"] == line for r in count_rows]))
            for line in ("12", "14", "18")
        ),
    ):
        comparisons[label] = dict(
            station_collapsed=metrics(observed[mask], baseline_mean[mask]),
            platform_aware=metrics(observed[mask], mean[mask]),
            baseline_transfers=float(baseline_transfers[mask & boarding].sum()),
            platform_aware_transfers=float(transfers[mask & boarding].sum()),
        )
    report = [
        dict(
            line=r["line"],
            stop_id=r["gtfs_parent_stop_id"],
            stop_name=r["stop_name"],
            measurement_type=r["measurement_type"],
            observed=y,
            baseline=old,
            platform_aware=new,
            baseline_transfer=prior_transfers,
            platform_transfer=new_transfers,
            platform_start_or_end=event_flow - new_transfers,
            residual=y - new,
        )
        for r, y, old, new, prior_transfers, new_transfers, event_flow in zip(
            count_rows,
            observed,
            baseline_mean,
            mean,
            baseline_transfers,
            transfers,
            events,
            strict=True,
        )
    ]
    station_ids = np.asarray(idm.stop_id)[idm.node_stop_index[idm.link_tail]]
    bel_links = transfer & (station_ids == BEL_AIR)
    pairs_at_bel = defaultdict(float)
    for k in np.flatnonzero(bel_links):
        incoming, outgoing = (
            str(idm.trip_line_ref[idm.node_trip_index[n]])
            for n in (idm.link_tail[k], idm.link_head[k])
        )
        pairs_at_bel[incoming, outgoing] += flow[k]
    summary = dict(
        minimum_transfer_seconds=baseline["minimum_transfer_seconds"],
        routing_theta=baseline["routing_theta"],
        walking_speed_m_per_s=config.walking_speed_m_per_s,
        walking_weight=config.beta_walk,
        waiting_weight=config.beta_transfer,
        blocked_transfer_links=int(blocked.sum()),
        walked_link_count=int(np.count_nonzero(cross & ~blocked)),
        fixed_demand=float(demand.sum()),
        delivered_demand=delivered,
        network_cross_platform_transfers=float(flow[cross].sum()),
        bel_air_cross_platform_transfers=float(flow[bel_links & cross].sum()),
        bel_air_transfer_pairs=[
            dict(from_line=o, to_line=d, flow=float(value))
            for (o, d), value in sorted(pairs_at_bel.items())
        ],
        comparisons=comparisons,
    )
    output.mkdir(parents=True)
    write_rows(output / "row_comparison.csv", report)
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared-dir", type=Path, default=ROOT / "prepared_data")
    parser.add_argument(
        "--fit-dir", type=Path, default=ROOT / "fit_results" / "theta-1-min120"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "fit_results" / "platform-reassignment",
    )
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("The output directory already exists.")
    reassign(args.prepared_dir, args.fit_dir, args.output_dir)
