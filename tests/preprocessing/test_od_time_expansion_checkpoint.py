from __future__ import annotations

import json
from itertools import count
from pathlib import Path
from types import SimpleNamespace

import pytest

from public_transportation.domain import Metadata, ODDemand, Scenario, Stop, StopTime, TimeBin, TimeOfDay, Timetable, Trip
from public_transportation.domain.line import Line
from public_transportation.preprocessing import od_universe
from public_transportation.preprocessing.od_universe import (
    ODTimeExpansionInterrupted,
    generate_candidate_od_pairs,
    materialize_prior_demand_from_checkpoint,
    run_candidate_od_time_expansion,
)



def _scenario() -> Scenario:
    stops = [Stop("A", "A", 0.0, 0.0), Stop("B", "B", 0.0, 0.1), Stop("C", "C", 0.0, 0.2)]
    timetable = Timetable(
        trips=[Trip("T1", "L1")],
        stop_times=[
            StopTime("T1", "A", 1, TimeOfDay(8 * 3600), TimeOfDay(8 * 3600)),
            StopTime("T1", "B", 2, TimeOfDay(8 * 3600 + 600), TimeOfDay(8 * 3600 + 600)),
            StopTime("T1", "C", 3, TimeOfDay(8 * 3600 + 1200), TimeOfDay(8 * 3600 + 1200)),
        ],
    )
    return Scenario(
        metadata=Metadata("checkpoint-test"),
        stops=stops,
        lines=[Line("L1")],
        time_bins=[TimeBin("source", TimeOfDay(8 * 3600), TimeOfDay(9 * 3600))],
        demand=ODDemand([]),
        timetable=timetable,
    )


def _inputs() -> tuple[object, object, list[tuple[str, int, int]], dict[str, object]]:
    scenario = _scenario()
    universe = generate_candidate_od_pairs(
        scenario,
        source="network_ordered_pairs",
        active_service_only=True,
        connectivity_policy="directed_reachable",
    )
    bins = [("morning", 8 * 3600, 9 * 3600), ("later", 9 * 3600, 10 * 3600)]
    configuration = {
        "chunk_size_pairs": 1,
        "progress_interval_seconds": 0.001,
        "timetable_policy": "required",
        "maximum_transfers": 2,
        "maximum_initial_wait_seconds": 3600,
        "maximum_journey_seconds": 7200,
        "maximum_waiting_seconds": 3600,
        "package_revision": "test-revision",
    }
    return scenario, universe, bins, configuration


def test_checkpoint_emits_progress_and_completes_atomically(tmp_path: Path) -> None:
    scenario, universe, bins, configuration = _inputs()
    events: list[dict[str, object]] = []
    result = run_candidate_od_time_expansion(
        universe,
        bins,
        scenario=scenario,
        configuration=configuration,
        checkpoint_directory=tmp_path / "checkpoint",
        progress=lambda event: events.append(dict(event)),
    )
    assert result.status == "completed"
    assert result.completed_chunks == result.total_chunks
    assert [event["status"] for event in events][0] == "started"
    feasibility_events = [
        event for event in events if event.get("phase") == "feasibility_precompute"
    ]
    assert feasibility_events
    assert feasibility_events[0]["completed_units"] == 0
    assert feasibility_events[-1]["completed_units"] == feasibility_events[-1]["total_units"]
    assert any(
        event["completed_units"] > 0
        and event["predicted_remaining_seconds"] is not None
        for event in feasibility_events
    )
    expansion_events = [
        event for event in events if event.get("phase") == "od_time_expansion"
    ]
    assert expansion_events[0]["completed_units"] == 0
    first_completed = next(
        event for event in expansion_events if event["completed_units"] > 0
    )
    assert first_completed["predicted_remaining_seconds"] is not None
    assert expansion_events[-1]["predicted_remaining_seconds"] == pytest.approx(0.0)
    assert events[-1]["status"] == "completed"
    assert events[-1]["checkpoint_reusable"] is False
    assert events[-1]["eta_seconds"] is None or events[-1]["eta_seconds"] >= 0
    manifest = json.loads((result.checkpoint_directory / "manifest.json").read_text())
    progress = json.loads((result.checkpoint_directory / "progress.json").read_text())
    assert manifest["status"] == "completed"
    assert manifest["semantic_checksum"] == result.semantic_checksum
    assert progress["status"] == "completed"
    assert not list(result.checkpoint_directory.glob("*.tmp"))


def test_sigint_preserves_completed_chunks_and_resume_is_semantically_identical(tmp_path: Path) -> None:
    scenario, universe, bins, configuration = _inputs()
    checkpoint = tmp_path / "interrupted"

    def interrupt(event: dict[str, object]) -> None:
        # The expansion now also reports the checkpointed feasibility
        # precompute.  Interrupt the original chunk loop to preserve the
        # historical resume assertion below.
        if (
            event.get("phase") == "od_time_expansion"
            and event.get("status") == "running"
        ):
            raise KeyboardInterrupt

    with pytest.raises(ODTimeExpansionInterrupted):
        run_candidate_od_time_expansion(
            universe,
            bins,
            scenario=scenario,
            configuration=configuration,
            checkpoint_directory=checkpoint,
            progress=interrupt,
        )
    interrupted = json.loads((checkpoint / "manifest.json").read_text())
    assert interrupted["status"] == "interrupted"
    assert interrupted["completed_chunks"]
    resumed = run_candidate_od_time_expansion(
        universe,
        bins,
        scenario=scenario,
        configuration=configuration,
        checkpoint_directory=checkpoint,
    )
    fresh = run_candidate_od_time_expansion(
        universe,
        bins,
        scenario=scenario,
        configuration=configuration,
        checkpoint_directory=tmp_path / "fresh",
    )
    assert resumed.checkpoint_reused is True
    assert resumed.semantic_checksum == fresh.semantic_checksum
    assert resumed.expansion_fingerprint == fresh.expansion_fingerprint


def test_checkpoint_reuses_by_default_and_rejects_corruption_on_full_verify(tmp_path: Path) -> None:
    scenario, universe, bins, configuration = _inputs()
    checkpoint = tmp_path / "checkpoint"
    run_candidate_od_time_expansion(
        universe,
        bins,
        scenario=scenario,
        configuration=configuration,
        checkpoint_directory=checkpoint,
    )
    reused = run_candidate_od_time_expansion(
        universe,
        bins,
        scenario=scenario,
        configuration=configuration,
        checkpoint_directory=checkpoint,
    )
    assert reused.status == "reused"
    assert reused.checkpoint_reused is True
    chunk = next(checkpoint.glob("chunk-*.jsonl"))
    chunk.write_text(chunk.read_text() + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="size|checksum"):
        run_candidate_od_time_expansion(
            universe,
            bins,
            scenario=scenario,
            configuration=configuration,
            checkpoint_directory=checkpoint,
            verify="full",
        )


def test_changed_contract_rejects_resume(tmp_path: Path) -> None:
    scenario, universe, bins, configuration = _inputs()
    checkpoint = tmp_path / "checkpoint"
    run_candidate_od_time_expansion(
        universe,
        bins,
        scenario=scenario,
        configuration=configuration,
        checkpoint_directory=checkpoint,
    )
    changed = {**configuration, "chunk_size_pairs": 2}
    with pytest.raises(ValueError, match="identity_mismatch"):
        run_candidate_od_time_expansion(
            universe,
            bins,
            scenario=scenario,
            configuration=changed,
            checkpoint_directory=checkpoint,
            resume=True,
        )


def test_completed_checkpoint_materializes_exact_prior_schema(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scenario, universe, bins, configuration = _inputs()
    checkpoint = tmp_path / "checkpoint"
    result = run_candidate_od_time_expansion(
        universe,
        bins,
        scenario=scenario,
        configuration=configuration,
        checkpoint_directory=checkpoint,
    )
    output = tmp_path / "scenario" / "prior_demand.csv"
    events: list[dict[str, object]] = []
    # A short chunk can complete within one clock tick on Windows.
    ticks = count()
    monkeypatch.setattr(od_universe, "time", SimpleNamespace(monotonic=ticks.__next__))
    materialized = materialize_prior_demand_from_checkpoint(
        checkpoint,
        output,
        scenario=scenario,
        package_revision="test-revision",
        expansion_fingerprint=result.expansion_fingerprint,
        progress=lambda event: events.append(dict(event)),
    )
    lines = output.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "origin_stop_id,dest_stop_id,time_bin_id,flow"
    assert len(lines) == result.retained_cells + 1
    assert materialized.cell_count == result.retained_cells
    assert materialized.output_sha256
    assert materialized.fingerprint
    prior_events = [event for event in events if event["phase"] == "materialize_prior"]
    assert prior_events[0]["completed_units"] == 0
    assert prior_events[0]["predicted_remaining_seconds"] is None
    assert prior_events[1]["completed_units"] == 1
    assert prior_events[1]["predicted_remaining_seconds"] is not None
    assert prior_events[-1]["completed_units"] == prior_events[-1]["total_units"]
    assert prior_events[-1]["predicted_remaining_seconds"] == pytest.approx(0.0)
    assert prior_events[-1]["eta_seconds"] == pytest.approx(0.0)


def test_interrupted_checkpoint_resumes_before_materialization(tmp_path: Path) -> None:
    scenario, universe, bins, configuration = _inputs()
    checkpoint = tmp_path / "checkpoint"

    def interrupt(event: dict[str, object]) -> None:
        if event.get("status") == "running":
            raise KeyboardInterrupt

    with pytest.raises(ODTimeExpansionInterrupted):
        run_candidate_od_time_expansion(
            universe,
            bins,
            scenario=scenario,
            configuration=configuration,
            checkpoint_directory=checkpoint,
            progress=interrupt,
        )
    output = tmp_path / "prior.csv"
    with pytest.raises(ValueError, match="incomplete"):
        materialize_prior_demand_from_checkpoint(checkpoint, output)
    resumed = run_candidate_od_time_expansion(
        universe,
        bins,
        scenario=scenario,
        configuration=configuration,
        checkpoint_directory=checkpoint,
        resume=True,
    )
    materialize_prior_demand_from_checkpoint(
        checkpoint,
        output,
        scenario=scenario,
        package_revision="test-revision",
        expansion_fingerprint=resumed.expansion_fingerprint,
    )
    assert output.is_file()


def test_materialization_rejects_identity_or_checksum_failure_without_replacing_prior(
    tmp_path: Path,
) -> None:
    scenario, universe, bins, configuration = _inputs()
    checkpoint = tmp_path / "checkpoint"
    run_candidate_od_time_expansion(
        universe,
        bins,
        scenario=scenario,
        configuration=configuration,
        checkpoint_directory=checkpoint,
    )
    output = tmp_path / "prior.csv"
    output.write_text("old\n", encoding="utf-8")
    with pytest.raises(ValueError, match="fingerprint"):
        materialize_prior_demand_from_checkpoint(
            checkpoint,
            output,
            expansion_fingerprint="wrong",
        )
    assert output.read_text(encoding="utf-8") == "old\n"
    chunk = next(checkpoint.glob("chunk-*.jsonl"))
    chunk.write_text(chunk.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="size|checksum"):
        materialize_prior_demand_from_checkpoint(checkpoint, output)
    assert output.read_text(encoding="utf-8") == "old\n"
