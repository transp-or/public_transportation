"""Prepare and load the Geneva viewer's mapping and fixed-routing query sources."""

from dataclasses import asdict
import json
from types import SimpleNamespace

import jax
import numpy as np

from compare_gravity_models import (
    MINIMUM_TRANSFER_SECONDS,
    THETA,
    platform_assignment_fingerprint,
)
from fit_gravity import DAY, prepare_fixed_routing
from prepare_weekday_mapping import digest, write_json
from preprocess import GTFS_CHECKSUMS, verify_checksum
from reassign_platforms import platform_assignment
from public_transportation.inference.assignment_contract import (
    AssignmentArtifactIdentity,
    CanonicalAssignmentIndex,
    CanonicalMeasurement,
    CanonicalODTimeCell,
    CanonicalTimeInterval,
    fixed_routing_route_choice_fingerprint,
)
from public_transportation.inference.gravity.route_path_query import (
    RouteChoicePathQuery,
)
from public_transportation.inference.hierarchical_artifacts import package_revision
from public_transportation.inference.temporal_assignment_blocks import (
    TemporalBlockAssignmentOperator,
    TemporalBlockConstructionDiagnostics,
    TemporalBlockKey,
    TemporalSparseBlock,
)
from public_transportation.inference.temporal_assignment_persistence import (
    save_temporal_block_operator,
)


GRAPH_ARRAYS = (
    "tail",
    "head",
    "node_kind",
    "node_stop_index",
    "node_time_bin_index",
    "node_time_s",
    "node_trip_index",
    "link_type",
    "link_trip_index",
    "topo_order",
    "out_start",
    "out_links_csr",
)
GRAPH_LABELS = ("node_stop_id", "node_stop_name", "trip_id", "trip_line_ref")


@jax.enable_x64()
def prepare_query_sources(panel, layout, gtfs, output, fit_source_revision):
    if fit_source_revision != package_revision():
        raise ValueError(
            "Use the saved fit's package revision to prepare its viewer sources."
        )
    for name, checksum in GTFS_CHECKSUMS.items():
        verify_checksum(gtfs / name, checksum)
    if (
        panel.manifest["routing_theta"] != THETA
        or panel.manifest["minimum_transfer_seconds"] != MINIMUM_TRANSFER_SECONDS
    ):
        raise ValueError("The saved mapping uses different routing settings.")
    inputs, idm, _, pairs, blocked, _, _ = platform_assignment(
        gtfs, MINIMUM_TRANSFER_SECONDS
    )
    if (
        platform_assignment_fingerprint(idm, inputs, blocked)
        != panel.operator.assignment_fingerprint
        or str(idm.fingerprint) != panel.operator.graph_fingerprint
        or tuple((o, d, DAY) for o, d in pairs) != layout.od_keys
    ):
        raise ValueError(
            "Prepared routing does not match the saved assignment and OD order."
        )
    graph = inputs.graph
    origins = np.asarray(graph.node_time_bin_index) == 0
    bounds = [
        np.unique(np.round(np.asarray(values)[origins] * 60).astype(int))
        for values in (graph.node_bin_start_min, graph.node_bin_end_min)
    ]
    if any(len(value) != 1 for value in bounds):
        raise ValueError(
            "Expected one shared service-day interval in the routing graph."
        )
    interval = CanonicalTimeInterval(DAY, *(int(value[0]) for value in bounds))
    index = CanonicalAssignmentIndex(
        time_intervals=(interval,),
        demand_cells=tuple(
            CanonicalODTimeCell(i, origin, dest, day, "free", i)
            for i, (origin, dest, day) in enumerate(layout.od_keys)
        ),
        measurements=tuple(
            CanonicalMeasurement(
                i,
                f"{row['service_date']}:{row['line']}:{row['gtfs_parent_stop_id']}:{row['measurement_type']}",
                row["measurement_type"],
                row["gtfs_parent_stop_id"],
                DAY,
            )
            for i, row in enumerate(panel.counts)
        ),
        source_od_layout_fingerprint=layout.fingerprint,
        source_compact_layout_fingerprint=panel.layout.fingerprint,
    )
    matrix = np.asarray(panel.operator.matrix)
    row, column = np.nonzero(matrix)
    coefficients = matrix[row, column]
    identity = AssignmentArtifactIdentity(
        canonical_index_fingerprint=index.artifact_fingerprint,
        network_fingerprint=str(idm.fingerprint),
        timetable_fingerprint=GTFS_CHECKSUMS["stop_times.txt"],
        temporal_discretization_fingerprint=index.artifact_fingerprint,
        route_choice_fingerprint=fixed_routing_route_choice_fingerprint(THETA),
        departure_choice_fingerprint=panel.operator.assignment_fingerprint,
        feasibility_fingerprint=panel.layout.fingerprint,
        measurement_mapping_fingerprint=panel.operator.mapping_fingerprint,
        coefficient_policy_fingerprint="exact-nonzero-copy-v1",
        numeric_dtype=str(matrix.dtype),
    )
    block = TemporalSparseBlock(
        TemporalBlockKey(DAY, DAY), row, column, coefficients, *matrix.shape
    )
    artifact = TemporalBlockAssignmentOperator(
        index,
        identity,
        (block,),
        np.asarray(panel.operator.fixed_measurement_offset),
        TemporalBlockConstructionDiagnostics(
            0.0,
            block.nonzero_entries,
            float(np.abs(coefficients).sum()),
            0.0,
            0.0,
            matrix.shape[1],
        ),
    )
    save_temporal_block_operator(output / "mapping", artifact)

    print(
        "Preparing fixed route-choice probabilities; no demand is assigned.", flush=True
    )
    routing = prepare_fixed_routing(inputs=inputs, theta=THETA)
    path = output / "routing.npz"
    np.savez_compressed(
        path,
        **{
            name: np.asarray(getattr(graph, name))
            for name in GRAPH_ARRAYS + GRAPH_LABELS
        },
        group_dest_node=np.asarray(routing.group_dest_node),
        probability=np.asarray(routing.group_link_probability),
        mask=np.asarray(routing.effective_group_link_mask),
    )
    write_json(
        output / "routing_manifest.json",
        {
            "schema_version": 1,
            "payload_sha256": digest(path),
            "assignment_fingerprint": panel.operator.assignment_fingerprint,
            "mapping_artifact_fingerprint": identity.fingerprint,
            "route_choice_fingerprint": identity.route_choice_fingerprint,
            "intervals": [asdict(interval)],
        },
    )
    return artifact


def load_route_query(service):
    """Factory used by the generic viewer service; never prepares routing."""
    root = service.artifact.directory.parent
    manifest = json.loads((root / "routing_manifest.json").read_text(encoding="utf-8"))
    path = root / "routing.npz"
    if (
        manifest["schema_version"] != 1
        or manifest["mapping_artifact_fingerprint"]
        != service.artifact.identity.fingerprint
        or manifest["assignment_fingerprint"]
        != service.bundle.manifest["provenance"]["assignment_fingerprint"]
        or manifest["payload_sha256"] != digest(path)
    ):
        raise ValueError(
            "The saved route-choice source does not match the viewer bundle."
        )
    with np.load(path, allow_pickle=False) as payload:
        graph = SimpleNamespace(
            **{name: payload[name] for name in GRAPH_ARRAYS + GRAPH_LABELS}
        )
        destinations = payload["group_dest_node"]
        probability, mask = payload["probability"], payload["mask"]
    if probability.shape != mask.shape or probability.shape != (
        len(destinations),
        len(graph.tail),
    ):
        raise ValueError("Invalid saved destination-group probabilities.")
    return RouteChoicePathQuery(
        graph=graph,
        group_dest_node=destinations,
        time_intervals=tuple(
            CanonicalTimeInterval(**item) for item in manifest["intervals"]
        ),
        mapping_artifact_fingerprint=manifest["mapping_artifact_fingerprint"],
        fit_fingerprint=service.bundle.manifest["model_fingerprint"],
        route_choice_fingerprint=manifest["route_choice_fingerprint"],
        number_of_groups=len(destinations),
        # Apply the same effective mask as build_response: the numerical
        # probability clamp may leave placeholders on disabled links.
        probability_for_group=lambda group: (
            np.where(mask[group], probability[group], 0),
            mask[group],
        ),
    )
