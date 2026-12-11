from __future__ import annotations

import hashlib
import json
import math
import shutil
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import public_transportation.inference.direct_scheduled_temporal_builder as temporal_builder_module
import public_transportation.inference.temporal_assignment_persistence as persistence_module

from public_transportation.assignment import AssignmentConfig
from public_transportation.assignment.assign import prepare_assignment
from public_transportation.domain import Scenario
from public_transportation.inference.assignment_adapter import (
    build_assignment_inputs,
    prepare_fixed_routing,
)
from public_transportation.inference.assignment_contract import (
    AssignmentCompatibilityError,
    AssignmentArtifactIdentity,
    AssignmentOperator,
    CanonicalMeasurement,
    CanonicalTimeInterval,
    build_canonical_assignment_index,
)
from public_transportation.inference.compact_od_assignment_layout import (
    build_compact_od_assignment_layout,
)
from public_transportation.inference.direct_scheduled_temporal_builder import (
    DirectScheduledGravityOperator,
    PreparedArtifactUnavailableError,
    _finalize_temporal_blocks,
    activate_direct_scheduled_temporal_operator,
    prepare_direct_scheduled_temporal_operator,
)
from public_transportation.inference.construction_control import (
    ConstructionDeadline,
    ConstructionPhase,
    ConstructionProgressReporter,
)
from public_transportation.inference.fixed_routing_measurement_operator import (
    prepare_fixed_routing_measurement_operator,
)
from public_transportation.inference.fixed_routing_sharded_builder import (
    ShardedConstructionConfig,
)
from public_transportation.inference.od_parameter_layout import ODParameterLayout
from public_transportation.inference.measurement_support_preflight import (
    UnsupportedPositiveBoardingError,
    audit_positive_boarding_support,
    load_positive_boarding_support_cache,
    write_positive_boarding_support_cache,
)
from public_transportation.inference.scheduled_reference_operator import (
    ScheduledTimeExpandedReferenceOperator,
    build_scheduled_reference_artifact_identity,
)
from public_transportation.inference.temporal_assignment_blocks import (
    PackedTemporalBlockAssignmentOperator,
    TemporalSupportProfileConfig,
    build_chunked_temporal_block_operator,
    build_exact_temporal_block_operator,
    profile_temporal_block_support,
)
from public_transportation.inference.temporal_assignment_sparse_backend import (
    CSRCSCTemporalAssignmentOperator,
)
from public_transportation.inference.sharded_sparse_operator import shard_path
from public_transportation.inference.sharded_fixed_routing import (
    FixedRoutingPreparationConfig,
)
from public_transportation.inference.temporal_assignment_persistence import (
    _file_sha256,
    _load_validated_operator_cache,
    adopt_completed_preflight,
    load_temporal_block_operator,
    materialize_operator_cache_from_adopted_preflight,
    reuse_or_build_temporal_block_operator,
    temporal_block_cache_path,
)
from public_transportation.measurement.mapping import AggregationSpec

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "docs/source/examples/simple_example_02"
NETWORK_FILES = (
    "metadata.json",
    "stops.csv",
    "lines.csv",
    "trips.csv",
    "stop_times.csv",
    "time_bins.csv",
)


@pytest.fixture(scope="module")
def artifacts(tmp_path_factory):
    directory = tmp_path_factory.mktemp("scheduled-reference")
    for name in NETWORK_FILES:
        shutil.copy2(EXAMPLE / "data" / name, directory / name)
    shutil.copy2(
        EXAMPLE / "pre_processing/results/demand.csv", directory / "demand.csv"
    )
    scenario = Scenario.from_folder(directory, strict=True)
    return prepare_assignment(scenario=scenario, config=AssignmentConfig())


def _spec(num_links: int) -> AggregationSpec:
    links = np.arange(min(num_links, 8), dtype=np.int32)
    return AggregationSpec(
        num_measurements=3,
        measurement_index=np.arange(links.size, dtype=np.int32) % 3,
        link_index=links,
    )


def _layout(num_od: int, *, fixed_positive: bool) -> ODParameterLayout:
    fixed = (0,) if fixed_positive else ()
    free = tuple(index for index in range(num_od) if index not in fixed)
    return ODParameterLayout(
        num_od_total=num_od,
        od_keys=tuple(
            (f"origin-{index}", "destination", "period") for index in range(num_od)
        ),
        free_od_indices=free,
        fixed_od_indices=fixed,
        fixed_od_values=(4.0,) if fixed_positive else (),
        free_baseline_values=tuple(1.0 for _ in free),
        fixed_zero_indices=(),
        fixed_positive_indices=fixed,
    )


def _canonical_index(layout: ODParameterLayout):
    return build_canonical_assignment_index(
        parameter_layout=layout,
        time_intervals=(CanonicalTimeInterval("period", 0, 3600),),
        measurements=tuple(
            CanonicalMeasurement(
                row_index=index,
                measurement_id=f"measurement-{index}",
                event="boarding" if index % 2 == 0 else "alighting",
                location_id=f"stop-{index}",
                interval_id="period",
            )
            for index in range(3)
        ),
    )


def _scheduled_operator(*, inputs, spec, index, theta=1.0):
    identity = build_scheduled_reference_artifact_identity(
        inputs=inputs,
        spec=spec,
        canonical_index=index,
        theta=theta,
        temporal_discretization_fingerprint="one-period",
        departure_choice_fingerprint="scenario-departure-bins",
        feasibility_fingerprint="assignment-config",
        coefficient_policy_fingerprint="exact-float32",
    )
    return ScheduledTimeExpandedReferenceOperator(
        inputs=inputs,
        spec=spec,
        canonical_index=index,
        theta=theta,
        identity=identity,
    )


@pytest.mark.parametrize("fixed_positive", [False, True])
def test_scheduled_reference_matches_fixed_routing_products_and_offset(
    artifacts, fixed_positive
):
    full_inputs = build_assignment_inputs(artifacts=artifacts)
    layout = _layout(
        int(full_inputs.od_origin_node.shape[0]), fixed_positive=fixed_positive
    )
    compact = build_compact_od_assignment_layout(parameter_layout=layout)
    inputs = build_assignment_inputs(artifacts=artifacts, compact_layout=compact)
    spec = _spec(inputs.graph.num_links)
    index = _canonical_index(layout)
    scheduled = _scheduled_operator(inputs=inputs, spec=spec, index=index)
    routing = prepare_fixed_routing(inputs=inputs, theta=1.0)
    fixed = prepare_fixed_routing_measurement_operator(
        inputs=inputs,
        routing=routing,
        spec=spec,
        assignment_fingerprint="scheduled-reference-test",
        compact_layout=compact,
        od_layout_fingerprint=layout.fingerprint,
        representation="dense",
        chunk_size=8,
    )
    demand = jnp.linspace(0.25, 3.0, layout.num_free, dtype=jnp.float32)
    residual = jnp.asarray([0.5, -0.25, 1.5], dtype=jnp.float32)

    np.testing.assert_allclose(
        scheduled.matvec(demand), fixed.jax_matvec(demand), rtol=4e-5, atol=4e-5
    )
    np.testing.assert_allclose(
        scheduled.rmatvec(residual),
        fixed.jax_rmatvec(residual),
        rtol=4e-5,
        atol=4e-5,
    )
    np.testing.assert_allclose(
        scheduled.fixed_measurement_offset,
        fixed.fixed_measurement_offset,
        rtol=4e-5,
        atol=4e-5,
    )
    assert isinstance(scheduled, AssignmentOperator)
    assert scheduled.representation == "scheduled_time_expanded_reference"


def test_scheduled_reference_adjoint_identity(artifacts):
    inputs = build_assignment_inputs(artifacts=artifacts)
    layout = _layout(int(inputs.od_origin_node.shape[0]), fixed_positive=False)
    operator = _scheduled_operator(
        inputs=inputs,
        spec=_spec(inputs.graph.num_links),
        index=_canonical_index(layout),
    )
    demand = jnp.linspace(0.1, 2.0, layout.num_free, dtype=jnp.float32)
    residual = jnp.asarray([0.7, -0.4, 1.2], dtype=jnp.float32)

    lhs = jnp.vdot(operator.matvec(demand), residual)
    rhs = jnp.vdot(demand, operator.rmatvec(residual))
    np.testing.assert_allclose(lhs, rhs, rtol=4e-5, atol=4e-5)


def test_scheduled_reference_rejects_identity_mismatch(artifacts):
    inputs = build_assignment_inputs(artifacts=artifacts)
    layout = _layout(int(inputs.od_origin_node.shape[0]), fixed_positive=False)
    index = _canonical_index(layout)
    identity = build_scheduled_reference_artifact_identity(
        inputs=inputs,
        spec=_spec(inputs.graph.num_links),
        canonical_index=index,
        theta=2.0,
        temporal_discretization_fingerprint="one-period",
        departure_choice_fingerprint="scenario-departure-bins",
        feasibility_fingerprint="assignment-config",
        coefficient_policy_fingerprint="exact-float32",
    )

    with pytest.raises(AssignmentCompatibilityError, match="route-choice"):
        ScheduledTimeExpandedReferenceOperator(
            inputs=inputs,
            spec=_spec(inputs.graph.num_links),
            canonical_index=index,
            theta=1.0,
            identity=identity,
        )


def test_temporal_support_profile_is_conservative_and_temporally_bounded():
    layout = ODParameterLayout(
        num_od_total=2,
        od_keys=(("o", "d", "early"), ("o", "d", "late")),
        free_od_indices=(0, 1),
        fixed_od_indices=(),
        fixed_od_values=(),
        free_baseline_values=(1.0, 1.0),
        fixed_zero_indices=(),
        fixed_positive_indices=(),
    )
    index = build_canonical_assignment_index(
        parameter_layout=layout,
        time_intervals=(
            CanonicalTimeInterval("early", 0, 600),
            CanonicalTimeInterval("middle", 600, 1200),
            CanonicalTimeInterval("late", 3600, 4200),
        ),
        measurements=(
            CanonicalMeasurement(0, "early-board", "boarding", "a", "early"),
            CanonicalMeasurement(1, "middle-board", "boarding", "b", "middle"),
            CanonicalMeasurement(2, "late-alight", "alighting", "c", "late"),
        ),
    )
    profile = profile_temporal_block_support(
        canonical_index=index,
        config=TemporalSupportProfileConfig(maximum_journey_duration_seconds=900),
    )

    assert profile.dense_candidate_entries == 6
    assert profile.total_candidate_entries == 3
    assert profile.excluded_by_temporal_structure == 3
    assert {
        (item.key.measurement_interval_id, item.key.departure_interval_id)
        for item in profile.blocks
    } == {
        ("early", "early"),
        ("middle", "early"),
        ("late", "late"),
    }
    assert profile.projected_storage_bytes > 0


def test_exact_temporal_blocks_match_scheduled_reference_and_report_progress(
    artifacts,
):
    inputs = build_assignment_inputs(artifacts=artifacts)
    layout = _layout(int(inputs.od_origin_node.shape[0]), fixed_positive=False)
    reference = _scheduled_operator(
        inputs=inputs,
        spec=_spec(inputs.graph.num_links),
        index=_canonical_index(layout),
    )
    progress = []
    operator = build_exact_temporal_block_operator(
        reference=reference, progress=progress.append
    )
    demand = jnp.linspace(0.1, 2.0, layout.num_free, dtype=jnp.float32)
    residual = jnp.asarray([0.4, -0.7, 1.3], dtype=jnp.float32)

    np.testing.assert_allclose(
        operator.matvec(demand), reference.matvec(demand), rtol=4e-5, atol=4e-5
    )
    np.testing.assert_allclose(
        operator.rmatvec(residual), reference.rmatvec(residual), rtol=4e-5, atol=4e-5
    )
    assert progress[-1].completed_columns == layout.num_free
    assert progress[-1].predicted_remaining_seconds == 0.0
    assert progress[-1].status == "completed"
    assert progress[-1].eta_confidence == "high"
    assert progress[0].completed_columns > 0
    assert operator.diagnostics.columns_processed == layout.num_free
    assert operator.diagnostics.removed_l1_mass == 0.0
    assert operator.diagnostics.nonzero_entries == sum(
        block.nonzero_entries for block in operator.blocks
    )


def test_temporal_block_construction_honors_deadline(artifacts):
    inputs = build_assignment_inputs(artifacts=artifacts)
    layout = _layout(int(inputs.od_origin_node.shape[0]), fixed_positive=False)
    reference = _scheduled_operator(
        inputs=inputs,
        spec=_spec(inputs.graph.num_links),
        index=_canonical_index(layout),
    )
    with pytest.raises(TimeoutError, match="0/"):
        build_exact_temporal_block_operator(
            reference=reference, absolute_deadline=0.0, clock=lambda: 1.0
        )


def test_temporal_block_artifact_reuses_and_rejects_incompatibility(
    artifacts, tmp_path
):
    inputs = build_assignment_inputs(artifacts=artifacts)
    layout = _layout(int(inputs.od_origin_node.shape[0]), fixed_positive=False)
    reference = _scheduled_operator(
        inputs=inputs,
        spec=_spec(inputs.graph.num_links),
        index=_canonical_index(layout),
    )
    first, first_reused = reuse_or_build_temporal_block_operator(
        cache_root=tmp_path, reference=reference
    )
    second, second_reused = reuse_or_build_temporal_block_operator(
        cache_root=tmp_path, reference=reference
    )
    demand = jnp.linspace(0.2, 1.7, layout.num_free, dtype=jnp.float32)

    assert not first_reused
    assert second_reused
    np.testing.assert_array_equal(second.matvec(demand), first.matvec(demand))
    incompatible = replace(reference.identity, timetable_fingerprint="changed")
    with pytest.raises(AssignmentCompatibilityError, match="timetable_fingerprint"):
        load_temporal_block_operator(
            temporal_block_cache_path(tmp_path, reference.identity),
            expected_identity=incompatible,
            expected_canonical_index=reference.canonical_index,
        )


def test_completed_preflight_adoption_materializes_and_reuses_packed_cache(
    artifacts, tmp_path, monkeypatch
):
    inputs = build_assignment_inputs(artifacts=artifacts)
    layout = _layout(int(inputs.od_origin_node.shape[0]), fixed_positive=False)
    reference = _scheduled_operator(
        inputs=inputs,
        spec=_spec(inputs.graph.num_links),
        index=_canonical_index(layout),
    )
    artifact_directory = temporal_block_cache_path(
        tmp_path / "artifacts", reference.identity
    )
    operator, reused = reuse_or_build_temporal_block_operator(
        cache_root=tmp_path / "artifacts", reference=reference
    )
    assert not reused
    preflight_path = tmp_path / "manifests" / "preflight.json"
    preflight_path.parent.mkdir(parents=True)
    preflight_path.write_text(
        json.dumps(
            {
                "status": "completed",
                "result": {
                    "completed_phase": 6,
                    "recommendation": {},
                    "artifact_identity_fingerprint": reference.identity.fingerprint,
                    "assignment_fingerprint": reference.identity.timetable_fingerprint,
                    "binding_fingerprint": reference.canonical_index.binding_fingerprint,
                    "canonical_index_fingerprint": reference.canonical_index.artifact_fingerprint,
                },
            }
        ),
        encoding="utf-8",
    )
    checkpoint_root = tmp_path / "checkpoints"
    certificate = adopt_completed_preflight(
        preflight_manifest=preflight_path,
        artifact_directory=artifact_directory,
        expected_identity=reference.identity,
        expected_canonical_index=reference.canonical_index,
        checkpoint_directory=checkpoint_root,
    )
    assert certificate.is_file()
    certificate_payload = json.loads(certificate.read_text(encoding="utf-8"))
    assert certificate_payload["provenance"]["legacy_completed_preflight"] is True
    cache_directory = (
        checkpoint_root / reference.identity.fingerprint / "temporal_operator_cache"
    )
    materialize_operator_cache_from_adopted_preflight(
        artifact_directory=artifact_directory,
        certificate_path=certificate,
        cache_directory=cache_directory,
    )
    assert (cache_directory / "manifest.json").is_file()
    original_load = np.load
    opened: list[str] = []

    def recording_load(file, *args, **kwargs):
        opened.append(str(file))
        return original_load(file, *args, **kwargs)

    monkeypatch.setattr(np, "load", recording_load)

    def fail_if_block_materialized(*args, **kwargs):
        raise AssertionError("packed-cache activation materialized a source block")

    monkeypatch.setattr(
        persistence_module, "TemporalSparseBlock", fail_if_block_materialized
    )
    progress_events: list[dict[str, object]] = []
    reporter = ConstructionProgressReporter(
        ConstructionDeadline.unlimited(),
        progress_events.append,
        minimum_interval_seconds=0.0,
    )
    loaded = load_temporal_block_operator(
        artifact_directory,
        expected_identity=reference.identity,
        expected_canonical_index=reference.canonical_index,
        validated_cache_directory=cache_directory,
        reporter=reporter,
    )
    assert not any("blocks" in Path(path).parts for path in opened)
    assert isinstance(loaded, PackedTemporalBlockAssignmentOperator)
    # Loading and sparse execution must not materialize the legacy block view.
    assert loaded._blocks is None
    assert isinstance(loaded.row_indices, np.memmap)
    assert isinstance(loaded.column_indices, np.memmap)
    assert isinstance(loaded.values, np.memmap)
    assert isinstance(loaded.offsets, np.memmap)
    assert isinstance(loaded.fixed_measurement_offset, np.memmap)
    packed_events = [
        event
        for event in progress_events
        if event.get("cache_validation_stage") == "packed_cache_loading"
    ]
    assert packed_events
    assert packed_events[-1]["status"] == "completed"
    assert packed_events[-1]["completed_units"] == 1
    assert packed_events[-1]["total_units"] == 1
    hit_events = [
        event for event in progress_events if event.get("packed_cache_hit") is True
    ]
    assert hit_events
    assert hit_events[-1]["cache_hits"] == 1
    assert hit_events[-1]["completed_units"] == 1
    assert hit_events[-1]["total_units"] == 1
    packed_backend = CSRCSCTemporalAssignmentOperator(loaded)
    assert loaded._blocks is None
    demand = jnp.linspace(0.2, 1.7, layout.num_free, dtype=jnp.float32)
    residual = jnp.asarray([0.5, -0.25, 1.5], dtype=jnp.float32)
    np.testing.assert_array_equal(loaded.matvec(demand), operator.matvec(demand))
    np.testing.assert_array_equal(loaded.rmatvec(residual), operator.rmatvec(residual))
    np.testing.assert_allclose(
        packed_backend.matvec(demand), operator.matvec(demand), rtol=1e-6, atol=1e-6
    )
    np.testing.assert_allclose(
        packed_backend.rmatvec(residual),
        operator.rmatvec(residual),
        rtol=1e-6,
        atol=1e-6,
    )

    # Corrupt a copy because the original cache is still memory-mapped.
    corrupt_cache = tmp_path / "corrupt_packed_cache"
    shutil.copytree(cache_directory, corrupt_cache)
    packed_values_path = corrupt_cache / "values.npy"
    packed_values = np.load(packed_values_path, allow_pickle=False)
    assert packed_values.size
    packed_values = np.array(packed_values, copy=True)
    packed_values[0] += 1.0
    np.save(packed_values_path, packed_values)
    assert (
        _load_validated_operator_cache(
            cache_directory=corrupt_cache,
            expected_identity=reference.identity,
            expected_canonical_index=reference.canonical_index,
            artifact_manifest_sha256=_file_sha256(artifact_directory / "manifest.json"),
            verify="full",
        )
        is None
    )


def test_completed_preflight_adoption_rejects_incomplete_or_mismatched_manifest(
    artifacts, tmp_path
):
    inputs = build_assignment_inputs(artifacts=artifacts)
    layout = _layout(int(inputs.od_origin_node.shape[0]), fixed_positive=False)
    reference = _scheduled_operator(
        inputs=inputs,
        spec=_spec(inputs.graph.num_links),
        index=_canonical_index(layout),
    )
    artifact_directory = temporal_block_cache_path(
        tmp_path / "artifacts", reference.identity
    )
    reuse_or_build_temporal_block_operator(
        cache_root=tmp_path / "artifacts", reference=reference
    )
    incomplete = tmp_path / "incomplete.json"
    incomplete.write_text(json.dumps({"status": "running"}), encoding="utf-8")
    with pytest.raises(ValueError, match="status='completed'"):
        adopt_completed_preflight(
            preflight_manifest=incomplete,
            artifact_directory=artifact_directory,
            expected_identity=reference.identity,
            expected_canonical_index=reference.canonical_index,
            checkpoint_directory=tmp_path / "checkpoints",
        )
    mismatched = tmp_path / "mismatched.json"
    mismatched.write_text(
        json.dumps(
            {
                "status": "completed",
                "result": {
                    "completed_phase": 6,
                    "recommendation": {},
                    "artifact_identity_fingerprint": "different",
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(AssignmentCompatibilityError):
        adopt_completed_preflight(
            preflight_manifest=mismatched,
            artifact_directory=artifact_directory,
            expected_identity=reference.identity,
            expected_canonical_index=reference.canonical_index,
            checkpoint_directory=tmp_path / "checkpoints",
        )


def test_positive_boarding_support_cache_round_trip_is_identity_bound(tmp_path):
    layout = ODParameterLayout(
        num_od_total=1,
        od_keys=(("origin", "destination", "period"),),
        free_od_indices=(0,),
        fixed_od_indices=(),
        fixed_od_values=(),
        free_baseline_values=(1.0,),
        fixed_zero_indices=(),
        fixed_positive_indices=(),
    )
    index = build_canonical_assignment_index(
        parameter_layout=layout,
        time_intervals=(CanonicalTimeInterval("period", 0, 3600),),
        measurements=(
            CanonicalMeasurement(0, "board", "boarding", "origin", "period"),
        ),
    )
    report = audit_positive_boarding_support(
        canonical_index=index,
        observations=np.asarray([2.0]),
        supported_measurement_rows=np.asarray([0]),
        stage="realized_operator_support",
    )
    directory = tmp_path / "support-cache"
    write_positive_boarding_support_cache(
        directory=directory,
        report=report,
        supported_measurement_rows=np.asarray([0]),
        artifact_identity_fingerprint="artifact",
        artifact_manifest_sha256="artifact-manifest",
        operator_cache_manifest_sha256="operator-manifest",
        canonical_index=index,
        observations=np.asarray([2.0]),
        mapping_info=None,
        fixed_zero_reasons_by_full_index=None,
    )
    loaded = load_positive_boarding_support_cache(
        directory=directory,
        artifact_identity_fingerprint="artifact",
        artifact_manifest_sha256="artifact-manifest",
        operator_cache_manifest_sha256="operator-manifest",
        canonical_index=index,
        observations=np.asarray([2.0]),
        mapping_info=None,
        fixed_zero_reasons_by_full_index=None,
    )
    assert loaded is not None
    rows, loaded_report = loaded
    np.testing.assert_array_equal(rows, np.asarray([0]))
    assert loaded_report.safe
    assert (
        load_positive_boarding_support_cache(
            directory=directory,
            artifact_identity_fingerprint="artifact",
            artifact_manifest_sha256="changed",
            operator_cache_manifest_sha256="operator-manifest",
            canonical_index=index,
            observations=np.asarray([2.0]),
            mapping_info=None,
            fixed_zero_reasons_by_full_index=None,
        )
        is None
    )


def test_temporal_block_cache_validation_reports_throttled_progress(
    artifacts, tmp_path
):
    inputs = build_assignment_inputs(artifacts=artifacts)
    layout = _layout(int(inputs.od_origin_node.shape[0]), fixed_positive=False)
    reference = _scheduled_operator(
        inputs=inputs,
        spec=_spec(inputs.graph.num_links),
        index=_canonical_index(layout),
    )
    operator, _ = reuse_or_build_temporal_block_operator(
        cache_root=tmp_path, reference=reference
    )
    directory = temporal_block_cache_path(tmp_path, reference.identity)
    manifest_before = (directory / "manifest.json").read_bytes()
    block_bytes_before = {
        path.name: path.read_bytes() for path in (directory / "blocks").glob("*.npz")
    }

    events: list[dict[str, object]] = []
    reporter = ConstructionProgressReporter(
        ConstructionDeadline.unlimited(),
        events.append,
        minimum_interval_seconds=0.0,
    )
    loaded = load_temporal_block_operator(
        directory,
        expected_identity=reference.identity,
        expected_canonical_index=reference.canonical_index,
        reporter=reporter,
    )

    cache_events = [
        event
        for event in events
        if event["phase"] == ConstructionPhase.CACHE_VALIDATION.value
    ]
    load_events = [
        event
        for event in cache_events
        if event.get("cache_validation_stage") == "temporal_block_load"
    ]
    assert load_events
    total_blocks = len(operator.blocks)
    assert load_events[0]["completed_units"] == 0
    assert load_events[0]["total_units"] == total_blocks
    assert load_events[0]["predicted_remaining_seconds"] is None
    counts = [int(event["completed_units"]) for event in load_events]
    assert counts == sorted(counts)
    assert counts[-1] == total_blocks
    assert load_events[-1]["status"] == "completed"
    first_completed = next(
        event for event in load_events if int(event["completed_units"]) > 0
    )
    assert math.isfinite(float(first_completed["predicted_remaining_seconds"]))
    assert first_completed["throughput_units_per_second"] > 0.0
    assert (
        first_completed["eta_lower_seconds"]
        <= first_completed["predicted_remaining_seconds"]
        <= first_completed["eta_upper_seconds"]
    )
    assert load_events[-1]["predicted_remaining_seconds"] == 0.0
    assert load_events[-1]["eta_confidence"] == "high"
    assert load_events[-1]["eta_lower_seconds"] == 0.0
    assert load_events[-1]["eta_upper_seconds"] == 0.0
    assert loaded.identity.fingerprint == operator.identity.fingerprint
    assert (directory / "manifest.json").read_bytes() == manifest_before
    assert {
        path.name: path.read_bytes() for path in (directory / "blocks").glob("*.npz")
    } == block_bytes_before

    throttled_events: list[dict[str, object]] = []
    throttled_reporter = ConstructionProgressReporter(
        ConstructionDeadline.unlimited(clock=lambda: 0.0),
        throttled_events.append,
        minimum_interval_seconds=10.0,
        clock=lambda: 0.0,
    )
    load_temporal_block_operator(
        directory,
        expected_identity=reference.identity,
        expected_canonical_index=reference.canonical_index,
        reporter=throttled_reporter,
    )
    throttled_cache_events = [
        event
        for event in throttled_events
        if event["phase"] == ConstructionPhase.CACHE_VALIDATION.value
    ]
    assert len(throttled_cache_events) == 2
    assert throttled_cache_events[-1]["completed_units"] == total_blocks
    assert throttled_cache_events[-1]["predicted_remaining_seconds"] == 0.0
    assert throttled_cache_events[-1]["eta_confidence"] == "high"


def test_temporal_block_artifact_rejects_corrupt_payload(artifacts, tmp_path):
    inputs = build_assignment_inputs(artifacts=artifacts)
    layout = _layout(int(inputs.od_origin_node.shape[0]), fixed_positive=False)
    reference = _scheduled_operator(
        inputs=inputs,
        spec=_spec(inputs.graph.num_links),
        index=_canonical_index(layout),
    )
    operator, _ = reuse_or_build_temporal_block_operator(
        cache_root=tmp_path, reference=reference
    )
    assert operator.blocks
    directory = temporal_block_cache_path(tmp_path, reference.identity)
    block_path = sorted((directory / "blocks").glob("*.npz"))[0]
    with np.load(block_path, allow_pickle=False) as data:
        rows = data["row_indices"]
        columns = data["column_indices"]
        values = np.array(data["values"], copy=True)
    values[0] += 1.0
    np.savez(block_path, row_indices=rows, column_indices=columns, values=values)

    with pytest.raises(ValueError, match="missing or corrupt"):
        load_temporal_block_operator(
            directory,
            expected_identity=reference.identity,
            expected_canonical_index=reference.canonical_index,
        )


def test_chunked_constructor_compiles_once_and_pads_final_chunk(artifacts):
    inputs = build_assignment_inputs(artifacts=artifacts)
    layout = _layout(int(inputs.od_origin_node.shape[0]), fixed_positive=False)
    reference = _scheduled_operator(
        inputs=inputs,
        spec=_spec(inputs.graph.num_links),
        index=_canonical_index(layout),
    )
    exact = build_exact_temporal_block_operator(reference=reference)
    progress = []
    chunk_size = 5
    chunked = build_chunked_temporal_block_operator(
        reference=reference,
        chunk_size=chunk_size,
        progress=progress.append,
    )
    demand = jnp.linspace(0.1, 2.0, layout.num_free, dtype=jnp.float32)
    residual = jnp.asarray([0.3, -0.8, 1.1], dtype=jnp.float32)

    np.testing.assert_allclose(
        chunked.matvec(demand), exact.matvec(demand), rtol=4e-5, atol=4e-5
    )
    np.testing.assert_allclose(
        chunked.rmatvec(residual), exact.rmatvec(residual), rtol=4e-5, atol=4e-5
    )
    assert chunked.diagnostics.compilation_count == 1
    assert chunked.diagnostics.num_chunks == math.ceil(layout.num_free / chunk_size)
    assert chunked.diagnostics.chunk_shape == (chunk_size, 3)
    assert progress[-1].completed_columns == layout.num_free
    assert progress[-1].status == "completed"
    assert progress[-1].eta_confidence == "high"
    first_completed = next(item for item in progress if item.completed_columns > 0)
    assert first_completed.predicted_remaining_seconds is not None
    assert layout.num_free % chunk_size != 0


def test_csr_csc_backend_matches_blocks_and_supplies_jax_adjoint(artifacts):
    inputs = build_assignment_inputs(artifacts=artifacts)
    layout = _layout(int(inputs.od_origin_node.shape[0]), fixed_positive=False)
    reference = _scheduled_operator(
        inputs=inputs,
        spec=_spec(inputs.graph.num_links),
        index=_canonical_index(layout),
    )
    blocks = build_chunked_temporal_block_operator(reference=reference, chunk_size=3)
    sparse_backend = CSRCSCTemporalAssignmentOperator(blocks)
    demand = jnp.linspace(0.2, 1.8, layout.num_free, dtype=jnp.float32)
    residual = jnp.asarray([0.6, -0.2, 1.4], dtype=jnp.float32)

    np.testing.assert_allclose(
        sparse_backend.matvec(demand), blocks.matvec(demand), rtol=1e-6, atol=1e-6
    )
    np.testing.assert_allclose(
        sparse_backend.rmatvec(residual),
        blocks.rmatvec(residual),
        rtol=1e-6,
        atol=1e-6,
    )
    gradient = jax.grad(lambda value: jnp.vdot(sparse_backend.matvec(value), residual))(
        demand
    )
    np.testing.assert_allclose(
        gradient, sparse_backend.rmatvec(residual), rtol=1e-6, atol=1e-6
    )
    compiled = jax.jit(sparse_backend.matvec)(demand)
    np.testing.assert_allclose(compiled, blocks.matvec(demand), rtol=1e-6, atol=1e-6)
    assert sparse_backend.metrics.nonzero_entries == blocks.diagnostics.nonzero_entries
    assert sparse_backend.metrics.total_bytes > 0
    assert sparse_backend.representation == "temporal_csr_csc"


def _direct_config():
    return ShardedConstructionConfig(
        od_chunk_size=8,
        measurement_block_size=2,
        worker_memory_budget_bytes=100_000_000,
        target_nonzeros_per_storage_shard=2,
        maximum_nonzeros_per_storage_shard=16,
        manifest_checkpoint_shards=1,
    )


def test_direct_resumable_builder_matches_reference_and_reuses_artifact(
    artifacts, tmp_path
):
    full_inputs = build_assignment_inputs(artifacts=artifacts)
    layout = _layout(int(full_inputs.od_origin_node.shape[0]), fixed_positive=True)
    compact = build_compact_od_assignment_layout(parameter_layout=layout)
    inputs = build_assignment_inputs(artifacts=artifacts, compact_layout=compact)
    routing = prepare_fixed_routing(inputs=inputs, theta=1.0)
    spec = _spec(inputs.graph.num_links)
    index = _canonical_index(layout)
    reference = _scheduled_operator(inputs=inputs, spec=spec, index=index)
    first = prepare_direct_scheduled_temporal_operator(
        checkpoint_root=tmp_path / "checkpoints",
        artifact_root=tmp_path / "artifacts",
        inputs=inputs,
        routing=routing,
        spec=spec,
        compact_layout=compact,
        canonical_index=index,
        observations=np.zeros(index.number_of_measurements),
        identity=reference.identity,
        assignment_fingerprint="direct-scheduled-public-example",
        od_layout_fingerprint=layout.fingerprint,
        config=_direct_config(),
    )
    cached_progress: list[dict[str, object]] = []
    cached_reporter = ConstructionProgressReporter(
        ConstructionDeadline.unlimited(),
        cached_progress.append,
        minimum_interval_seconds=0.0,
    )
    second = prepare_direct_scheduled_temporal_operator(
        reporter=cached_reporter,
        checkpoint_root=tmp_path / "unused-checkpoints",
        artifact_root=tmp_path / "artifacts",
        inputs=inputs,
        routing=routing,
        spec=spec,
        compact_layout=compact,
        canonical_index=index,
        observations=np.zeros(index.number_of_measurements),
        identity=reference.identity,
        assignment_fingerprint="direct-scheduled-public-example",
        od_layout_fingerprint=layout.fingerprint,
        config=_direct_config(),
    )
    demand = jnp.linspace(0.1, 2.0, layout.num_free, dtype=jnp.float32)
    residual = jnp.asarray([0.25, -0.5, 1.3], dtype=jnp.float32)

    np.testing.assert_allclose(
        first.operator.matvec(demand), reference.matvec(demand), rtol=5e-5, atol=5e-5
    )
    np.testing.assert_allclose(
        first.operator.rmatvec(residual),
        reference.rmatvec(residual),
        rtol=5e-5,
        atol=5e-5,
    )
    np.testing.assert_allclose(
        first.operator.fixed_measurement_offset,
        reference.fixed_measurement_offset,
        rtol=5e-5,
        atol=5e-5,
    )
    assert first.source is not None
    assert first.source.manifest.complete
    assert not first.temporal_artifact_reused
    assert second.temporal_artifact_reused
    assert second.source is None
    cached_load_events = [
        event
        for event in cached_progress
        if event.get("cache_validation_stage") == "temporal_block_load"
    ]
    assert cached_load_events
    assert (
        cached_load_events[-1]["completed_units"]
        == cached_load_events[-1]["total_units"]
    )
    cached_support_events = [
        event
        for event in cached_progress
        if event.get("cache_validation_stage") == "realized_operator_support"
    ]
    assert cached_support_events
    assert cached_support_events[-1]["status"] == "completed"
    assert (
        cached_support_events[-1]["completed_units"]
        == cached_support_events[-1]["total_units"]
    )
    assert cached_support_events[0]["predicted_remaining_seconds"] is None
    first_support_completed = next(
        event for event in cached_support_events if int(event["completed_units"]) > 0
    )
    assert math.isfinite(float(first_support_completed["predicted_remaining_seconds"]))
    assert first_support_completed["throughput_units_per_second"] > 0.0
    assert (
        first_support_completed["eta_lower_seconds"]
        <= first_support_completed["predicted_remaining_seconds"]
        <= first_support_completed["eta_upper_seconds"]
    )
    assert cached_support_events[-1]["predicted_remaining_seconds"] == 0.0
    assert cached_support_events[-1]["eta_confidence"] == "high"
    np.testing.assert_array_equal(
        second.operator.matvec(demand), first.operator.matvec(demand)
    )


def test_direct_builder_resumes_after_interruption(artifacts, tmp_path):
    inputs = build_assignment_inputs(artifacts=artifacts)
    layout = _layout(int(inputs.od_origin_node.shape[0]), fixed_positive=False)
    compact = build_compact_od_assignment_layout(parameter_layout=layout)
    routing = prepare_fixed_routing(inputs=inputs, theta=1.0)
    spec = _spec(inputs.graph.num_links)
    index = _canonical_index(layout)
    reference = _scheduled_operator(inputs=inputs, spec=spec, index=index)

    def interrupt(event):
        if event["completed_shards"] == 1:
            raise RuntimeError("simulated direct-construction interruption")

    with pytest.raises(RuntimeError, match="simulated direct-construction"):
        prepare_direct_scheduled_temporal_operator(
            checkpoint_root=tmp_path,
            artifact_root=None,
            inputs=inputs,
            routing=routing,
            spec=spec,
            compact_layout=compact,
            canonical_index=index,
            observations=np.zeros(index.number_of_measurements),
            identity=reference.identity,
            assignment_fingerprint="direct-resume",
            od_layout_fingerprint=layout.fingerprint,
            config=_direct_config(),
            progress=interrupt,
        )
    resumed = prepare_direct_scheduled_temporal_operator(
        checkpoint_root=tmp_path,
        artifact_root=None,
        inputs=inputs,
        routing=routing,
        spec=spec,
        compact_layout=compact,
        canonical_index=index,
        observations=np.zeros(index.number_of_measurements),
        identity=reference.identity,
        assignment_fingerprint="direct-resume",
        od_layout_fingerprint=layout.fingerprint,
        config=_direct_config(),
    )

    assert resumed.source is not None
    assert resumed.source.reused_shards >= 1
    assert resumed.source.manifest.complete


def test_direct_builder_selectively_rebuilds_corrupt_shard(artifacts, tmp_path):
    inputs = build_assignment_inputs(artifacts=artifacts)
    layout = _layout(int(inputs.od_origin_node.shape[0]), fixed_positive=False)
    compact = build_compact_od_assignment_layout(parameter_layout=layout)
    routing = prepare_fixed_routing(inputs=inputs, theta=1.0)
    spec = _spec(inputs.graph.num_links)
    index = _canonical_index(layout)
    reference = _scheduled_operator(inputs=inputs, spec=spec, index=index)
    first = prepare_direct_scheduled_temporal_operator(
        checkpoint_root=tmp_path,
        artifact_root=None,
        inputs=inputs,
        routing=routing,
        spec=spec,
        compact_layout=compact,
        canonical_index=index,
        observations=np.zeros(index.number_of_measurements),
        identity=reference.identity,
        assignment_fingerprint="direct-repair",
        od_layout_fingerprint=layout.fingerprint,
        config=_direct_config(),
    )
    assert first.source is not None
    damaged = shard_path(
        first.checkpoint_directory, first.source.manifest.expected_shards[0]
    )
    damaged.write_bytes(b"corrupt")
    repaired = prepare_direct_scheduled_temporal_operator(
        checkpoint_root=tmp_path,
        artifact_root=None,
        inputs=inputs,
        routing=routing,
        spec=spec,
        compact_layout=compact,
        canonical_index=index,
        observations=np.zeros(index.number_of_measurements),
        identity=reference.identity,
        assignment_fingerprint="direct-repair",
        od_layout_fingerprint=layout.fingerprint,
        config=_direct_config(),
    )

    assert repaired.source is not None
    assert repaired.source.rejected_shards == 1
    assert repaired.source.rebuilt_shards == 1


def _activation_arguments(artifacts, tmp_path):
    inputs = build_assignment_inputs(artifacts=artifacts)
    layout = _layout(int(inputs.od_origin_node.shape[0]), fixed_positive=False)
    compact = build_compact_od_assignment_layout(parameter_layout=layout)
    spec = _spec(inputs.graph.num_links)
    index = _canonical_index(layout)
    reference = _scheduled_operator(inputs=inputs, spec=spec, index=index)
    calls = []

    def routing_factory():
        calls.append(True)
        return prepare_fixed_routing(inputs=inputs, theta=1.0)

    return dict(
        checkpoint_root=tmp_path / "checkpoints",
        artifact_root=tmp_path / "artifacts",
        activation_policy="build_or_reuse",
        inputs=inputs,
        routing_factory=routing_factory,
        theta=1.0,
        spec=spec,
        compact_layout=compact,
        canonical_index=index,
        observations=np.zeros(index.number_of_measurements),
        identity=reference.identity,
        assignment_fingerprint="direct-activation",
        od_layout_fingerprint=layout.fingerprint,
        config=_direct_config(),
    ), calls


def test_direct_activation_declines_unjustified_build_without_routing(
    artifacts, tmp_path
):
    arguments, routing_calls = _activation_arguments(artifacts, tmp_path)
    result = activate_direct_scheduled_temporal_operator(
        mode="auto",
        expected_evaluations=5,
        construction_seconds=20.0,
        reference_evaluation_seconds=2.0,
        operator_evaluation_seconds=0.5,
        **arguments,
    )

    assert result.operator is None
    assert not result.decision.activated
    assert "does not exceed" in result.decision.reason
    assert result.decision.break_even_evaluations == pytest.approx(20.0 / 1.5)
    assert routing_calls == []


def test_direct_activation_default_is_reuse_only(artifacts, tmp_path):
    arguments, routing_calls = _activation_arguments(artifacts, tmp_path)
    built = activate_direct_scheduled_temporal_operator(
        mode="direct",
        expected_evaluations=1,
        construction_seconds=None,
        reference_evaluation_seconds=2.0,
        operator_evaluation_seconds=0.5,
        **arguments,
    )
    assert built.operator is not None
    assert len(routing_calls) == 1

    strict_arguments = dict(arguments)
    strict_arguments.pop("activation_policy")
    reused = activate_direct_scheduled_temporal_operator(
        mode="auto",
        expected_evaluations=1,
        construction_seconds=None,
        reference_evaluation_seconds=2.0,
        operator_evaluation_seconds=0.5,
        **strict_arguments,
    )
    assert reused.operator is not None
    assert reused.decision.cache_reused
    assert len(routing_calls) == 1


def test_direct_activation_reuse_only_missing_artifact_fails_closed(
    artifacts, tmp_path
):
    arguments, routing_calls = _activation_arguments(artifacts, tmp_path)
    arguments.pop("activation_policy")
    alternate = arguments["artifact_root"] / ("0" * 64)
    alternate.mkdir(parents=True)
    with pytest.raises(PreparedArtifactUnavailableError) as caught:
        activate_direct_scheduled_temporal_operator(
            mode="direct",
            expected_evaluations=1,
            construction_seconds=None,
            reference_evaluation_seconds=2.0,
            operator_evaluation_seconds=0.5,
            **arguments,
        )
    error = caught.value
    assert error.reason_code == "artifact_missing"
    assert error.expected_identity_fingerprint == arguments["identity"].fingerprint
    assert error.expected_artifact_directory.endswith(
        error.expected_identity_fingerprint
    )
    assert "explicit preparation" in error.remediation
    assert error.different_artifact_found
    assert routing_calls == []
    assert not (arguments["checkpoint_root"]).exists()


def test_direct_activation_reuse_only_reports_identity_mismatch_without_quarantine(
    artifacts, tmp_path
):
    arguments, routing_calls = _activation_arguments(artifacts, tmp_path)
    built = activate_direct_scheduled_temporal_operator(
        mode="direct",
        expected_evaluations=1,
        construction_seconds=None,
        reference_evaluation_seconds=2.0,
        operator_evaluation_seconds=0.5,
        **arguments,
    )
    assert built.operator is not None
    artifact = temporal_block_cache_path(
        arguments["artifact_root"], arguments["identity"]
    )
    manifest_path = artifact / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_identity = dict(manifest["identity"])
    manifest_identity["timetable_fingerprint"] = "different-timetable"
    changed_identity = AssignmentArtifactIdentity(**manifest_identity)
    manifest["identity"] = manifest_identity
    manifest["identity_fingerprint"] = changed_identity.fingerprint
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    before = manifest_path.read_bytes()
    strict_arguments = dict(arguments)
    strict_arguments.pop("activation_policy")
    with pytest.raises(PreparedArtifactUnavailableError) as caught:
        activate_direct_scheduled_temporal_operator(
            mode="auto",
            expected_evaluations=1,
            construction_seconds=None,
            reference_evaluation_seconds=2.0,
            operator_evaluation_seconds=0.5,
            verify="full",
            **strict_arguments,
        )
    error = caught.value
    assert error.reason_code == "artifact_identity_mismatch"
    assert "timetable_fingerprint" in error.details["mismatching_fields"]
    assert manifest_path.read_bytes() == before
    assert not tuple(artifact.parent.glob(f"{artifact.name}.invalid-*"))
    assert len(routing_calls) == 1


def test_direct_activation_reuse_only_rejects_incomplete_artifact_without_mutation(
    artifacts, tmp_path
):
    arguments, routing_calls = _activation_arguments(artifacts, tmp_path)
    built = activate_direct_scheduled_temporal_operator(
        mode="direct",
        expected_evaluations=1,
        construction_seconds=None,
        reference_evaluation_seconds=2.0,
        operator_evaluation_seconds=0.5,
        **arguments,
    )
    assert built.operator is not None
    artifact = temporal_block_cache_path(
        arguments["artifact_root"], arguments["identity"]
    )
    manifest_path = artifact / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["complete"] = False
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    before_entries = sorted(path.name for path in artifact.parent.iterdir())
    strict_arguments = dict(arguments)
    strict_arguments.pop("activation_policy")
    with pytest.raises(PreparedArtifactUnavailableError) as caught:
        activate_direct_scheduled_temporal_operator(
            mode="auto",
            expected_evaluations=1,
            construction_seconds=None,
            reference_evaluation_seconds=2.0,
            operator_evaluation_seconds=0.5,
            verify="full",
            **strict_arguments,
        )
    assert caught.value.reason_code == "artifact_incomplete"
    assert sorted(path.name for path in artifact.parent.iterdir()) == before_entries
    assert routing_calls == [True]


def test_direct_activation_reuse_only_rejects_corrupt_payload_without_quarantine(
    artifacts, tmp_path
):
    arguments, routing_calls = _activation_arguments(artifacts, tmp_path)
    built = activate_direct_scheduled_temporal_operator(
        mode="direct",
        expected_evaluations=1,
        construction_seconds=None,
        reference_evaluation_seconds=2.0,
        operator_evaluation_seconds=0.5,
        **arguments,
    )
    assert built.operator is not None
    artifact = temporal_block_cache_path(
        arguments["artifact_root"], arguments["identity"]
    )
    manifest_path = artifact / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["blocks"][0]["content_hash"] = "corrupt"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    strict_arguments = dict(arguments)
    strict_arguments.pop("activation_policy")
    with pytest.raises(PreparedArtifactUnavailableError) as caught:
        activate_direct_scheduled_temporal_operator(
            mode="auto",
            expected_evaluations=1,
            construction_seconds=None,
            reference_evaluation_seconds=2.0,
            operator_evaluation_seconds=0.5,
            **strict_arguments,
        )
    assert caught.value.reason_code == "artifact_payload_corrupt"
    assert not tuple(artifact.parent.glob(f"{artifact.name}.invalid-*"))
    assert routing_calls == [True]


def test_direct_activation_reuse_only_can_create_derived_cache_without_assembly(
    artifacts, tmp_path
):
    arguments, routing_calls = _activation_arguments(artifacts, tmp_path)
    built = activate_direct_scheduled_temporal_operator(
        mode="direct",
        expected_evaluations=1,
        construction_seconds=None,
        reference_evaluation_seconds=2.0,
        operator_evaluation_seconds=0.5,
        **arguments,
    )
    assert built.operator is not None
    checkpoint = Path(arguments["checkpoint_root"]) / arguments["identity"].fingerprint
    cache_directory = checkpoint / "temporal_operator_cache"
    shutil.rmtree(cache_directory)
    strict_arguments = dict(arguments)
    strict_arguments.pop("activation_policy")
    events: list[dict[str, object]] = []
    reused = activate_direct_scheduled_temporal_operator(
        mode="auto",
        expected_evaluations=1,
        construction_seconds=None,
        reference_evaluation_seconds=2.0,
        operator_evaluation_seconds=0.5,
        progress=events.append,
        **strict_arguments,
    )
    assert reused.operator is not None
    assert cache_directory.exists()
    assert not any(event["phase"] == "temporal_block_assembly" for event in events)
    assert any(
        event.get("cache_validation_stage") == "temporal_block_load" for event in events
    )
    assert len(routing_calls) == 1


def test_direct_activation_mode_off_remains_disabled(artifacts, tmp_path):
    arguments, routing_calls = _activation_arguments(artifacts, tmp_path)
    arguments.pop("activation_policy")
    result = activate_direct_scheduled_temporal_operator(
        mode="off",
        expected_evaluations=1,
        construction_seconds=None,
        reference_evaluation_seconds=2.0,
        operator_evaluation_seconds=0.5,
        **arguments,
    )
    assert result.operator is None
    assert not result.decision.activated
    assert routing_calls == []
    assert not arguments["checkpoint_root"].exists()


def test_direct_activation_rejects_unsupported_positive_boarding_before_routing(
    artifacts, tmp_path
):
    arguments, routing_calls = _activation_arguments(artifacts, tmp_path)
    inputs = arguments["inputs"]
    active_origins = np.asarray(inputs.od_origin_node)
    tails = np.asarray(inputs.graph.tail)
    ineligible = np.flatnonzero(~np.isin(tails, active_origins))
    assert ineligible.size
    spec = AggregationSpec(
        num_measurements=3,
        measurement_index=np.arange(3, dtype=np.int32),
        link_index=np.full(3, ineligible[0], dtype=np.int32),
    )
    arguments["spec"] = spec
    arguments["identity"] = _scheduled_operator(
        inputs=inputs,
        spec=spec,
        index=arguments["canonical_index"],
    ).identity
    arguments["observations"] = np.asarray([5.0, 0.0, 0.0])

    with pytest.raises(UnsupportedPositiveBoardingError) as caught:
        activate_direct_scheduled_temporal_operator(
            mode="direct",
            expected_evaluations=1,
            construction_seconds=None,
            reference_evaluation_seconds=2.0,
            operator_evaluation_seconds=0.5,
            **arguments,
        )

    assert routing_calls == []
    assert caught.value.report.stage == "canonical_origin_support"
    assert caught.value.report.issues[0].row_index == 0
    assert caught.value.report_path is not None
    assert caught.value.report_path.exists()


def test_direct_activation_builds_then_fresh_call_reuses_without_routing(
    artifacts, tmp_path
):
    arguments, routing_calls = _activation_arguments(artifacts, tmp_path)
    built = activate_direct_scheduled_temporal_operator(
        mode="direct",
        expected_evaluations=0,
        construction_seconds=None,
        reference_evaluation_seconds=2.0,
        operator_evaluation_seconds=0.5,
        **arguments,
    )
    assert isinstance(built.operator, DirectScheduledGravityOperator)
    assert built.operator.representation == "direct_scheduled_temporal_blocks_csr_csc"
    assert len(routing_calls) == 1
    assert built.construction is not None

    activation_events: list[dict[str, object]] = []
    reused = activate_direct_scheduled_temporal_operator(
        progress=activation_events.append,
        mode="auto",
        expected_evaluations=0,
        construction_seconds=None,
        reference_evaluation_seconds=2.0,
        operator_evaluation_seconds=0.5,
        **arguments,
    )
    assert reused.operator is not None
    assert reused.decision.cache_reused
    assert reused.construction is None
    assert len(routing_calls) == 1
    activation_load_events = [
        event
        for event in activation_events
        if event.get("cache_validation_stage") == "temporal_block_load"
    ]
    assert activation_load_events
    assert (
        activation_load_events[-1]["completed_units"]
        == activation_load_events[-1]["total_units"]
    )
    assert activation_load_events[-1]["predicted_remaining_seconds"] == 0.0
    assert activation_load_events[-1]["eta_confidence"] == "high"
    activation_support_events = [
        event
        for event in activation_events
        if event.get("cache_validation_stage") == "realized_operator_support"
    ]
    assert activation_support_events
    assert activation_support_events[-1]["status"] == "completed"
    assert (
        activation_support_events[-1]["completed_units"]
        == activation_support_events[-1]["total_units"]
    )
    assert activation_support_events[-1]["predicted_remaining_seconds"] == 0.0
    assert activation_support_events[-1]["eta_confidence"] == "high"
    vector = jnp.ones(reused.operator.num_free_od, dtype=jnp.float32)
    matrix = jnp.stack((vector, 2.0 * vector), axis=1)
    np.testing.assert_allclose(
        reused.operator.jax_matmat(matrix),
        jnp.stack(
            (
                reused.operator.jax_matvec(vector),
                reused.operator.jax_matvec(2.0 * vector),
            ),
            axis=1,
        ),
    )

    def expired_clock():
        return 50.0

    expired = ConstructionDeadline.from_absolute(49.0, clock=expired_clock)
    reused_after_deadline = activate_direct_scheduled_temporal_operator(
        mode="auto",
        expected_evaluations=0,
        construction_seconds=None,
        reference_evaluation_seconds=2.0,
        operator_evaluation_seconds=0.5,
        deadline=expired,
        **arguments,
    )
    assert reused_after_deadline.operator is not None
    assert reused_after_deadline.decision.cache_reused
    assert reused_after_deadline.termination is None
    assert len(routing_calls) == 1


def test_direct_construction_quarantines_invalid_final_artifact(artifacts, tmp_path):
    arguments, routing_calls = _activation_arguments(artifacts, tmp_path)
    artifact = temporal_block_cache_path(
        arguments["artifact_root"], arguments["identity"]
    )
    artifact.mkdir(parents=True)
    (artifact / "manifest.json").write_text("old-schema", encoding="utf-8")

    result = activate_direct_scheduled_temporal_operator(
        mode="direct",
        expected_evaluations=1,
        construction_seconds=None,
        reference_evaluation_seconds=2.0,
        operator_evaluation_seconds=0.5,
        **arguments,
    )

    assert result.operator is not None
    assert len(routing_calls) == 1
    assert artifact.exists()
    quarantined = tuple(artifact.parent.glob(f"{artifact.name}.invalid-*"))
    assert len(quarantined) == 1
    assert (quarantined[0] / "manifest.json").read_text(
        encoding="utf-8"
    ) == "old-schema"


def test_activation_stops_before_routing_with_structured_status(artifacts, tmp_path):
    arguments, routing_calls = _activation_arguments(artifacts, tmp_path)
    now = [10.0]
    deadline = ConstructionDeadline.from_budget(
        2.0, safety_margin_seconds=0.5, clock=lambda: now[0]
    )
    events = []
    result = activate_direct_scheduled_temporal_operator(
        mode="direct",
        expected_evaluations=1,
        construction_seconds=None,
        reference_evaluation_seconds=2.0,
        operator_evaluation_seconds=0.5,
        predicted_routing_seconds=1.51,
        deadline=deadline,
        progress=events.append,
        **arguments,
    )

    assert result.operator is None
    assert result.termination is not None
    assert result.termination.phase is ConstructionPhase.ROUTING_PREPARATION
    assert result.termination.checkpoint_reusable is False
    assert routing_calls == []
    assert events[-1]["status"] == "deadline_stopped"


def test_activation_stops_after_committed_shard_then_resumes(artifacts, tmp_path):
    arguments, routing_calls = _activation_arguments(artifacts, tmp_path)
    now = [10.0]
    deadline = ConstructionDeadline.from_budget(10.0, clock=lambda: now[0])
    events = []

    def stop_after_shard(event):
        events.append(event)
        if event["phase"] == "shard_construction" and event["status"] == "running":
            now[0] = 21.0

    stopped = activate_direct_scheduled_temporal_operator(
        mode="direct",
        expected_evaluations=1,
        construction_seconds=None,
        reference_evaluation_seconds=2.0,
        operator_evaluation_seconds=0.5,
        deadline=deadline,
        progress=stop_after_shard,
        **arguments,
    )
    assert stopped.termination is not None
    assert stopped.termination.phase is ConstructionPhase.SHARD_CONSTRUCTION
    assert stopped.termination.completed_units == 1
    assert stopped.termination.checkpoint_reusable

    resume_events = []
    resumed = activate_direct_scheduled_temporal_operator(
        mode="direct",
        expected_evaluations=1,
        construction_seconds=None,
        reference_evaluation_seconds=2.0,
        operator_evaluation_seconds=0.5,
        progress=resume_events.append,
        **arguments,
    )
    assert resumed.operator is not None
    planning = [event for event in resume_events if event["phase"] == "planning"]
    assert planning and planning[-1]["cache_hits"] == 1
    assert resumed.construction is not None
    assert resumed.construction.source is not None
    assert resumed.construction.source.reused_shards >= 1
    assert len(routing_calls) == 1
    shard_progress = [
        event
        for event in resume_events
        if event["phase"] == "shard_construction"
        and event["status"] == "running"
        and int(event["completed_units"] or 0) > 0
    ]
    assert shard_progress
    assert shard_progress[0]["predicted_remaining_seconds"] is not None
    shard_terminal = [
        event
        for event in resume_events
        if event["phase"] == "shard_construction" and event["status"] == "completed"
    ]
    assert shard_terminal
    assert shard_terminal[-1]["predicted_remaining_seconds"] == 0.0


def test_activation_reuses_persisted_support_after_planning_stop(
    artifacts, tmp_path, monkeypatch
):
    arguments, routing_calls = _activation_arguments(artifacts, tmp_path)
    now = [10.0]
    deadline = ConstructionDeadline.from_budget(10.0, clock=lambda: now[0])

    def stop_after_support(event):
        if event["phase"] == "support_discovery" and event["status"] == "completed":
            now[0] = 21.0

    stopped = activate_direct_scheduled_temporal_operator(
        mode="direct",
        expected_evaluations=1,
        construction_seconds=None,
        reference_evaluation_seconds=2.0,
        operator_evaluation_seconds=0.5,
        deadline=deadline,
        progress=stop_after_support,
        **arguments,
    )
    assert stopped.termination is not None
    assert stopped.termination.phase is ConstructionPhase.PLANNING
    assert stopped.termination.checkpoint_reusable
    assert (
        Path(stopped.termination.checkpoint_location) / "support_manifest.json"
    ).exists()
    assert len(routing_calls) == 1

    def forbidden_support_discovery(**_):
        raise AssertionError("compatible persisted support was recomputed")

    monkeypatch.setattr(
        "public_transportation.inference.fixed_routing_sharded_builder."
        "analyze_fixed_routing_origin_support",
        forbidden_support_discovery,
    )
    resumed = activate_direct_scheduled_temporal_operator(
        mode="direct",
        expected_evaluations=1,
        construction_seconds=None,
        reference_evaluation_seconds=2.0,
        operator_evaluation_seconds=0.5,
        **arguments,
    )
    assert resumed.operator is not None
    assert len(routing_calls) == 1


def test_activation_resumes_origin_support_at_next_destination_group(
    artifacts, tmp_path
):
    arguments, routing_calls = _activation_arguments(artifacts, tmp_path)
    now = [10.0]
    deadline = ConstructionDeadline.from_budget(10.0, clock=lambda: now[0])

    def stop_after_first_group(event):
        if (
            event["phase"] == "support_discovery"
            and event["status"] == "running"
            and event["completed_units"] == 1
        ):
            now[0] = 21.0

    stopped = activate_direct_scheduled_temporal_operator(
        mode="direct",
        expected_evaluations=1,
        construction_seconds=None,
        reference_evaluation_seconds=2.0,
        operator_evaluation_seconds=0.5,
        deadline=deadline,
        progress=stop_after_first_group,
        **arguments,
    )
    assert stopped.termination is not None
    assert stopped.termination.phase is ConstructionPhase.SUPPORT_DISCOVERY
    assert stopped.termination.completed_units == 1
    assert stopped.termination.checkpoint_reusable
    support_groups = Path(stopped.termination.checkpoint_location) / "support_groups"
    assert (support_groups / "group-000000.npz").exists()
    assert len(routing_calls) == 1

    resume_events = []
    resumed = activate_direct_scheduled_temporal_operator(
        mode="direct",
        expected_evaluations=1,
        construction_seconds=None,
        reference_evaluation_seconds=2.0,
        operator_evaluation_seconds=0.5,
        progress=resume_events.append,
        **arguments,
    )
    assert resumed.operator is not None
    group_hits = [
        event
        for event in resume_events
        if event["phase"] == "support_discovery"
        and event["status"] == "running"
        and event["cache_hits"] == 1
    ]
    assert group_hits and group_hits[0]["completed_units"] == 1
    assert len(routing_calls) == 1


def test_activation_stops_and_resumes_persistent_sharded_routing(artifacts, tmp_path):
    arguments, routing_calls = _activation_arguments(artifacts, tmp_path)
    routing_config = FixedRoutingPreparationConfig(
        maximum_groups_per_shard=1,
        maximum_retained_bytes_per_shard=8 * 1024 * 1024,
        maximum_temporary_bytes=64 * 1024 * 1024,
        progress_interval_groups=1,
        checkpoint_directory=tmp_path / "ignored-checkpoint",
        cache_directory=tmp_path / "ignored-cache",
        dispatch_safety_margin_seconds=0.0,
    )
    now = [10.0]
    deadline = ConstructionDeadline.from_budget(10.0, clock=lambda: now[0])
    stopped_events: list[dict[str, object]] = []

    def stop_after_first_routing_shard(event):
        stopped_events.append(event)
        if (
            event["phase"] == "routing_preparation"
            and event.get("routing_phase") == "shard_persisted"
            and event["completed_units"] == 1
        ):
            now[0] = 21.0

    stopped = activate_direct_scheduled_temporal_operator(
        mode="direct",
        expected_evaluations=1,
        construction_seconds=None,
        reference_evaluation_seconds=2.0,
        operator_evaluation_seconds=0.5,
        deadline=deadline,
        progress=stop_after_first_routing_shard,
        routing_preparation_config=routing_config,
        **arguments,
    )
    assert stopped.termination is not None
    assert stopped.termination.phase is ConstructionPhase.ROUTING_PREPARATION
    assert stopped.termination.completed_units == 1
    assert stopped.termination.checkpoint_reusable
    assert routing_calls == []
    json.dumps(stopped_events)
    stopped_routing_events = [
        event for event in stopped_events if event["phase"] == "routing_preparation"
    ]
    assert stopped_routing_events[0]["routing_phase"] == "planning"
    assert stopped_routing_events[0]["completed_units"] == 0
    assert stopped_routing_events[0]["total_units"] > 0
    assert stopped_routing_events[0]["total_destination_groups"] > 0
    assert stopped_routing_events[0]["eta_confidence"] == "unavailable"
    routing_subphases = {
        event.get("routing_phase")
        for event in stopped_events
        if event["phase"] == "routing_preparation"
    }
    assert {
        "trace",
        "lowering",
        "compilation",
        "batch_execution",
        "synchronization",
        "host_transfer",
        "shard_persisted",
    } <= routing_subphases
    assert (
        max(int(event.get("resident_routing_batches", 0)) for event in stopped_events)
        <= 1
    )

    resume_events: list[dict[str, object]] = []
    resumed = activate_direct_scheduled_temporal_operator(
        mode="direct",
        expected_evaluations=1,
        construction_seconds=None,
        reference_evaluation_seconds=2.0,
        operator_evaluation_seconds=0.5,
        progress=resume_events.append,
        routing_preparation_config=routing_config,
        **arguments,
    )
    assert resumed.operator is not None
    routing_events = [
        event for event in resume_events if event["phase"] == "routing_preparation"
    ]
    assert routing_events
    assert any(int(event["cache_hits"] or 0) >= 1 for event in routing_events)
    assert routing_events[0]["routing_phase"] == "planning"
    assert routing_events[0]["completed_units"] >= 1
    assert routing_events[0]["total_units"] == stopped_routing_events[0]["total_units"]
    assert routing_calls == []

    dense = prepare_direct_scheduled_temporal_operator(
        checkpoint_root=tmp_path / "dense-checkpoints",
        artifact_root=None,
        inputs=arguments["inputs"],
        routing=prepare_fixed_routing(inputs=arguments["inputs"], theta=1.0),
        spec=arguments["spec"],
        compact_layout=arguments["compact_layout"],
        canonical_index=arguments["canonical_index"],
        observations=arguments["observations"],
        identity=arguments["identity"],
        assignment_fingerprint=arguments["assignment_fingerprint"],
        od_layout_fingerprint=arguments["od_layout_fingerprint"],
        config=arguments["config"],
    )
    demand = jnp.arange(1, resumed.operator.num_free_od + 1, dtype=jnp.float32)
    weights = jnp.arange(1, resumed.operator.num_measurements + 1, dtype=jnp.float32)
    np.testing.assert_allclose(
        resumed.operator.jax_matvec(demand),
        dense.operator.jax_matvec(demand),
        rtol=1.0e-5,
        atol=1.0e-6,
    )
    np.testing.assert_allclose(
        resumed.operator.jax_rmatvec(weights),
        dense.operator.jax_rmatvec(weights),
        rtol=1.0e-5,
        atol=1.0e-6,
    )


def test_activation_reuses_temporal_fragment_after_finalization_stop(
    artifacts, tmp_path
):
    arguments, _ = _activation_arguments(artifacts, tmp_path)
    now = [10.0]
    deadline = ConstructionDeadline.from_budget(10.0, clock=lambda: now[0])

    def stop_after_fragment(event):
        if event["phase"] == "temporal_block_assembly" and event["status"] == "running":
            now[0] = 21.0

    stopped = activate_direct_scheduled_temporal_operator(
        mode="direct",
        expected_evaluations=1,
        construction_seconds=None,
        reference_evaluation_seconds=2.0,
        operator_evaluation_seconds=0.5,
        deadline=deadline,
        progress=stop_after_fragment,
        **arguments,
    )
    assert stopped.termination is not None
    assert stopped.termination.phase is ConstructionPhase.TEMPORAL_BLOCK_ASSEMBLY
    checkpoint = Path(stopped.termination.checkpoint_location)
    assert tuple((checkpoint / "temporal_fragments").glob("*.npz"))

    events = []
    resumed = activate_direct_scheduled_temporal_operator(
        mode="direct",
        expected_evaluations=1,
        construction_seconds=None,
        reference_evaluation_seconds=2.0,
        operator_evaluation_seconds=0.5,
        progress=events.append,
        **arguments,
    )
    assert resumed.operator is not None
    assembly = [
        event for event in events if event["phase"] == "temporal_block_assembly"
    ]
    assert any(event["cache_hits"] == 1 for event in assembly)
    assembly_progress = [
        event for event in assembly if int(event["completed_units"] or 0) > 0
    ]
    assert assembly_progress
    assert assembly_progress[0]["predicted_remaining_seconds"] is not None


def test_temporal_assembly_heartbeat_worker_reports_while_operation_is_active():
    # Keep the operation active until the actual worker has reported twice;
    # the wait timeout is only a watchdog for a broken worker.
    from threading import Event

    events = []
    received = Event()

    def record(event):
        events.append(event)
        if len(events) >= 2:
            received.set()

    reporter = ConstructionProgressReporter(
        ConstructionDeadline.unlimited(),
        record,
        minimum_interval_seconds=0.01,
    )
    heartbeat = temporal_builder_module._TemporalAssemblyHeartbeat(
        reporter=reporter, checkpoint_directory=None, total_units=1
    )
    heartbeat.begin_unit(key="shard", position=0)
    heartbeat.begin_substep("load_sparse_shard")
    with heartbeat:
        assert received.wait(timeout=60), "heartbeat worker did not report"
    reporter.flush()
    assert len(events) >= 2
    assert all(event["heartbeat"] for event in events)
    assert all(event["active_substep"] == "load_sparse_shard" for event in events)
    assert all(event["internal_eta_seconds"] is None for event in events)


def test_temporal_assembly_heartbeat_reports_inner_work_without_changing_artifacts(
    artifacts, tmp_path, monkeypatch
):
    arguments, _ = _activation_arguments(artifacts, tmp_path)
    built = activate_direct_scheduled_temporal_operator(
        mode="direct",
        expected_evaluations=1,
        construction_seconds=None,
        reference_evaluation_seconds=2.0,
        operator_evaluation_seconds=0.5,
        **arguments,
    )
    assert built.construction is not None
    construction = built.construction
    assert construction.source is not None
    source = construction.source
    expected_manifest = source.directory / "manifest.json"
    manifest_before = expected_manifest.read_bytes()
    artifact_manifest = (
        None
        if construction.artifact_directory is None
        else construction.artifact_directory / "manifest.json"
    )
    artifact_manifest_before = (
        None if artifact_manifest is None else artifact_manifest.read_bytes()
    )
    temporal_fragments = construction.checkpoint_directory / "temporal_fragments"
    fragment_hashes_before = (
        tuple(
            (path.name, hashlib.sha256(path.read_bytes()).hexdigest())
            for path in sorted(temporal_fragments.glob("*.npz"))
        )
        if temporal_fragments.exists()
        else ()
    )
    shard_hashes_before = tuple(
        hashlib.sha256(
            shard_path(source.directory, shard_identity).read_bytes()
        ).hexdigest()
        for shard_identity in source.manifest.expected_shards
    )

    last_shard_key = source.manifest.expected_shards[-1].key
    heartbeat = temporal_builder_module._TemporalAssemblyHeartbeat
    original_begin = heartbeat.begin_substep
    original_advance = heartbeat.advance_to
    now = 100.0

    # Drive the real heartbeat emission at explicit logical ticks, while the
    # real assembly code maintains its unit and substep state. No sleeping or
    # assumptions about the background thread's scheduling are needed.
    def clock():
        return now

    def tick(progress):
        nonlocal now
        now += 1.0
        progress._emit_heartbeat()
        progress.reporter.flush()

    def begin_substep(progress, name, **kwargs):
        original_begin(progress, name, **kwargs)
        if kwargs.get("counter_total") != 0:
            tick(progress)
        if name == "load_sparse_shard":
            tick(progress)

    def advance_to(progress, completed):
        original_advance(progress, completed)
        if progress._counter_total:
            tick(progress)

    monkeypatch.setattr(temporal_builder_module, "perf_counter", clock)
    monkeypatch.setattr(heartbeat, "__enter__", lambda progress: progress)
    monkeypatch.setattr(heartbeat, "begin_substep", begin_substep)
    monkeypatch.setattr(heartbeat, "advance_to", advance_to)
    monkeypatch.setattr(temporal_builder_module, "_TEMPORAL_PROGRESS_COUNTER_BATCH", 1)
    jsonl_path = tmp_path / "prepare.jsonl"

    def append_jsonl(event):
        with jsonl_path.open("a", encoding="utf-8") as output:
            output.write(json.dumps(event, allow_nan=False) + "\n")

    reporter = ConstructionProgressReporter(
        ConstructionDeadline.unlimited(clock=clock),
        append_jsonl,
        minimum_interval_seconds=0.01,
        clock=clock,
    )
    assembled = _finalize_temporal_blocks(
        construction=source,
        canonical_index=arguments["canonical_index"],
        identity=arguments["identity"],
        reporter=reporter,
        checkpoint_directory=None,
    )
    reporter.flush()

    lines = jsonl_path.read_text(encoding="utf-8").splitlines()
    events = [json.loads(line) for line in lines]
    final_heartbeats = [
        event
        for event in events
        if event.get("heartbeat") is True
        and event.get("current_unit") == last_shard_key
        and event.get("active_substep") == "load_sparse_shard"
    ]
    assert len(final_heartbeats) >= 2
    assert all(event["status"] == "running" for event in final_heartbeats)
    assert all(
        event["completed_units"] < event["total_units"] for event in final_heartbeats
    )
    assert all(event["internal_completed"] is None for event in final_heartbeats)
    assert all(event["internal_total"] is None for event in final_heartbeats)
    assert all(
        event["internal_progress_fraction"] is None for event in final_heartbeats
    )
    assert all(event["internal_eta_seconds"] is None for event in final_heartbeats)
    assert all(
        event["internal_eta_confidence"] == "unavailable" for event in final_heartbeats
    )
    assert all(
        event["predicted_remaining_seconds"] is None for event in final_heartbeats
    )
    assert all(
        event["unit_eta_confidence"] == "unavailable" for event in final_heartbeats
    )
    assert [event["unit_elapsed_seconds"] for event in final_heartbeats] == sorted(
        event["unit_elapsed_seconds"] for event in final_heartbeats
    )
    assert [event["operation_elapsed_seconds"] for event in final_heartbeats] == sorted(
        event["operation_elapsed_seconds"] for event in final_heartbeats
    )
    assert final_heartbeats[1]["operation_elapsed_seconds"] > (
        final_heartbeats[0]["operation_elapsed_seconds"]
    )

    grouping_events = [
        event
        for event in events
        if event.get("heartbeat") is True
        and event.get("active_substep") == "group_nonzero_entries_by_temporal_block"
    ]
    assert grouping_events
    by_unit: dict[str, list[dict[str, object]]] = {}
    for event in grouping_events:
        by_unit.setdefault(str(event["current_unit"]), []).append(event)
        completed = int(event["internal_completed"])
        total = int(event["internal_total"])
        assert event["internal_unit"] == "nonzero_entries"
        assert 0 <= completed <= total
        assert event["internal_progress_fraction"] == pytest.approx(completed / total)
        if event["internal_eta_seconds"] is not None:
            assert event["internal_eta_scope"] == "active_substep"
            assert event["internal_eta_confidence"] == "low"
    for unit_events in by_unit.values():
        counts = [int(event["internal_completed"]) for event in unit_events]
        assert counts == sorted(counts)

    post_shard_events = [
        event
        for event in events
        if event.get("current_unit") == "temporal_operator_finalization"
        and isinstance(event.get("inner_work"), dict)
    ]
    post_shard_substeps = {
        str(event["inner_work"]["name"]) for event in post_shard_events
    }
    assert "freeze_temporal_block_list" in post_shard_substeps
    assert "count_temporal_nonzero_entries" in post_shard_substeps
    assert "validate_temporal_operator_blocks" in post_shard_substeps
    assert any(
        event.get("phase") == "temporal_block_assembly"
        and event.get("status") == "completed"
        and event.get("current_unit") == "temporal_operator_finalization"
        for event in events
    )
    for event in post_shard_events:
        inner_work = event["inner_work"]
        if (
            inner_work["name"]
            in {
                "freeze_temporal_block_list",
                "count_temporal_nonzero_entries",
                "validate_temporal_operator_blocks",
            }
            and inner_work["predicted_remaining_seconds"] is not None
        ):
            assert inner_work["eta_scope"] == "active_substep"
            assert inner_work["eta_confidence"] == "low"

    baseline = construction.operator
    assert assembled.identity.fingerprint == baseline.identity.fingerprint
    assert assembled.diagnostics.nonzero_entries == baseline.diagnostics.nonzero_entries
    assert len(assembled.blocks) == len(baseline.blocks)
    for actual, expected in zip(assembled.blocks, baseline.blocks, strict=True):
        assert actual.key == expected.key
        np.testing.assert_array_equal(actual.row_indices, expected.row_indices)
        np.testing.assert_array_equal(actual.column_indices, expected.column_indices)
        np.testing.assert_array_equal(actual.values, expected.values)
    np.testing.assert_array_equal(
        assembled.fixed_measurement_offset, baseline.fixed_measurement_offset
    )
    assert expected_manifest.read_bytes() == manifest_before
    if artifact_manifest is not None:
        assert artifact_manifest.read_bytes() == artifact_manifest_before
    assert (
        tuple(
            (path.name, hashlib.sha256(path.read_bytes()).hexdigest())
            for path in sorted(temporal_fragments.glob("*.npz"))
        )
        if temporal_fragments.exists()
        else ()
    ) == fragment_hashes_before
    assert (
        tuple(
            hashlib.sha256(
                shard_path(source.directory, shard_identity).read_bytes()
            ).hexdigest()
            for shard_identity in source.manifest.expected_shards
        )
        == shard_hashes_before
    )


def test_temporal_assembly_progress_sink_is_safe_for_parallel_producers(tmp_path):
    jsonl_path = tmp_path / "parallel-prepare.jsonl"

    def append_jsonl(event):
        with jsonl_path.open("a", encoding="utf-8") as output:
            output.write(json.dumps(event, allow_nan=False) + "\n")

    reporter = ConstructionProgressReporter(
        ConstructionDeadline.unlimited(),
        append_jsonl,
        minimum_interval_seconds=0.0,
    )

    def emit_worker(worker_id):
        for completed in range(1, 5):
            reporter.emit_nonblocking(
                phase=ConstructionPhase.TEMPORAL_BLOCK_ASSEMBLY,
                status="running",
                completed_units=completed,
                total_units=4,
                current_unit=f"worker-{worker_id}",
                inner_work={
                    "name": "group_nonzero_entries_by_temporal_block",
                    "completed_units": completed,
                    "total_units": 4,
                    "unit": "nonzero_entries",
                },
            )

    with ThreadPoolExecutor(max_workers=4) as executor:
        tuple(executor.map(emit_worker, range(4)))
    reporter.flush()
    events = [
        json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines()
    ]
    assert len(events) == 16
    observed_counts: dict[str, list[int]] = {}
    for event in events:
        inner_work = event["inner_work"]
        completed = int(inner_work["completed_units"])
        total = int(inner_work["total_units"])
        assert 0 <= completed <= total
        observed_counts.setdefault(str(event["current_unit"]), []).append(completed)
    assert set(observed_counts) == {f"worker-{worker_id}" for worker_id in range(4)}
    for counts in observed_counts.values():
        assert counts == [1, 2, 3, 4]
