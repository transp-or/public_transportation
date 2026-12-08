"""Prepare and persist the shared station-line assignment for the five weekdays."""

import argparse
from dataclasses import asdict, dataclass, replace
from hashlib import file_digest, sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import jax
import numpy as np

from compare_gravity_models import (
    MINIMUM_TRANSFER_SECONDS,
    ROOT,
    THETA,
    shared_assignment,
)
from compare_weekdays import AUDIT, COUNTS, channel_key, matched_days
from fit_gravity import (
    CompactODAssignmentLayout,
    FixedRoutingMeasurementOperator,
    GravityFeatures,
    rows,
    write_rows,
)
from preprocess import GTFS_CHECKSUMS, verify_checksum
from public_transportation.inference.fixed_routing_measurement_operator import (
    load_fixed_routing_measurement_operator,
    save_fixed_routing_measurement_operator,
)

DEFAULT_MAPPING = ROOT / "weekday_mapping"
ARTIFACTS = (
    "linear_mapping.npz",
    "gravity_features.json",
    "od_layout.json",
    "od_index.csv",
    "measurement_index.csv",
    "counts.csv",
    "date_selection.csv",
    "count_coverage.csv",
)


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def write_json(path, payload):
    path.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def take_rows(operator, indices, fingerprint):
    matrix = operator.matrix[indices]
    nonzeros = int(np.count_nonzero(np.asarray(matrix)))
    return replace(
        operator,
        matrix=matrix,
        num_measurements=len(indices),
        mapping_fingerprint=fingerprint,
        fixed_measurement_offset=operator.fixed_measurement_offset[indices],
        metrics=replace(
            operator.metrics,
            dense_bytes=matrix.nbytes,
            stored_bytes=matrix.nbytes,
            nonzero_entries=nonzeros,
            total_entries=matrix.size,
            density=nonzeros / matrix.size,
        ),
    )


@jax.enable_x64()
def prepare(raw, prepared, output):
    if output.exists():
        raise FileExistsError(output)
    for filename, expected in GTFS_CHECKSUMS.items():
        verify_checksum(prepared / "gtfs" / filename, expected)
    reference = rows(prepared / "matched_daily_station_counts.csv")
    dates, selected, counts, date_audit, coverage = matched_days(raw, reference)
    if (len(dates), len(selected), len(counts)) != (5, 170, 850):
        raise ValueError("Unexpected weekday panel dimensions.")
    _, pairs, feasible, layout, features, operator = shared_assignment(
        prepared, reference
    )
    lookup = {channel_key(r): i for i, r in enumerate(reference)}
    indices = np.array([lookup[channel_key(r)] for r in selected], dtype="<i8")
    identity = sha256(
        operator.mapping_fingerprint.encode() + indices.tobytes()
    ).hexdigest()
    daily = take_rows(operator, indices, identity)
    stops = {
        r["stop_id"]: r["stop_name"] for r in rows(prepared / "gtfs" / "stops.txt")
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".weekday-mapping-", dir=output.parent) as work:
        stage = Path(work) / "result"
        stage.mkdir()
        save_fixed_routing_measurement_operator(daily, stage / "linear_mapping.npz")
        write_json(stage / "gravity_features.json", features.to_dict())
        write_json(stage / "od_layout.json", asdict(layout))
        write_rows(
            stage / "od_index.csv",
            [
                dict(
                    od_index=i,
                    operator_column=layout.full_to_compact[i] if ok else "",
                    origin=o,
                    origin_name=stops[o],
                    destination=d,
                    destination_name=stops[d],
                )
                for i, ((o, d), ok) in enumerate(zip(pairs, feasible, strict=True))
            ],
        )
        write_rows(
            stage / "measurement_index.csv",
            [
                dict(
                    measurement_index=i,
                    line=r["line"],
                    gtfs_parent_stop_id=r["gtfs_parent_stop_id"],
                    stop_name=r["stop_name"],
                    measurement_type=r["measurement_type"],
                )
                for i, r in enumerate(selected)
            ],
        )
        write_rows(
            stage / "counts.csv",
            [
                dict(measurement_index=i % len(selected), **r)
                for i, r in enumerate(counts)
            ],
        )
        write_rows(stage / "date_selection.csv", date_audit)
        write_rows(stage / "count_coverage.csv", coverage)
        write_json(
            stage / "manifest.json",
            dict(
                schema_version=1,
                artifact_type="geneva_weekday_assignment",
                dates=dates,
                rows_per_day=daily.num_measurements,
                free_od_cells=daily.num_free_od,
                assignment_fingerprint=daily.assignment_fingerprint,
                mapping_fingerprint=daily.mapping_fingerprint,
                layout_fingerprint=layout.fingerprint,
                routing_theta=THETA,
                minimum_transfer_seconds=MINIMUM_TRANSFER_SECONDS,
                inputs_sha256={
                    name: digest(raw / name)
                    for name in (COUNTS, AUDIT, "tpg-stops.csv")
                },
                gtfs_sha256=GTFS_CHECKSUMS,
                files_sha256={name: digest(stage / name) for name in ARTIFACTS},
            ),
        )
        stage.rename(output)
    print(
        f"Wrote the {daily.num_measurements} × {daily.num_free_od} linear mapping to {output}"
    )


@dataclass(frozen=True)
class WeekdayPanel:
    manifest: dict
    layout: CompactODAssignmentLayout
    features: GravityFeatures
    operator: FixedRoutingMeasurementOperator
    od_index: list
    counts: list
    observed: np.ndarray
    row_dates: np.ndarray


@jax.enable_x64()
def load_panel(path):
    path = Path(path)
    manifest = json.loads((path / "manifest.json").read_text())
    if (
        manifest["schema_version"] != 1
        or manifest["artifact_type"] != "geneva_weekday_assignment"
        or manifest["minimum_transfer_seconds"] != MINIMUM_TRANSFER_SECONDS
        or manifest["routing_theta"] != THETA
        or set(manifest["files_sha256"]) != set(ARTIFACTS)
    ):
        raise ValueError("Unsupported weekday mapping manifest.")
    for name, expected in manifest["files_sha256"].items():
        verify_checksum(path / name, expected)
    daily = load_fixed_routing_measurement_operator(path / "linear_mapping.npz")
    payload = json.loads((path / "od_layout.json").read_text())
    layout = CompactODAssignmentLayout(
        **{k: tuple(v) if isinstance(v, list) else v for k, v in payload.items()}
    )
    features = GravityFeatures.from_dict(
        json.loads((path / "gravity_features.json").read_text())
    )
    features.validate_compact_layout(layout)
    if (
        daily.assignment_fingerprint != manifest["assignment_fingerprint"]
        or daily.mapping_fingerprint != manifest["mapping_fingerprint"]
        or not (
            daily.compact_layout_fingerprint
            == layout.fingerprint
            == manifest["layout_fingerprint"]
        )
        or daily.num_measurements != manifest["rows_per_day"]
        or daily.num_free_od != manifest["free_od_cells"]
        or daily.num_free_od != len(layout.free_compact_indices)
        or daily.theta != THETA
    ):
        raise ValueError(
            "Mapping metadata differs from the weekday manifest or layout."
        )
    od_index = rows(path / "od_index.csv")
    if (
        len(od_index) != layout.num_od_total
        or [int(r["od_index"]) for r in od_index] != list(range(layout.num_od_total))
        or [int(r["operator_column"]) if r["operator_column"] else -1 for r in od_index]
        != list(layout.full_to_compact)
    ):
        raise ValueError("Invalid weekday OD index order.")
    measurements = rows(path / "measurement_index.csv")
    counts = rows(path / "counts.csv")
    expected = list(enumerate(map(channel_key, measurements)))
    if len(expected) != daily.num_measurements or len(counts) != len(expected) * len(
        manifest["dates"]
    ):
        raise ValueError("Invalid weekday measurement panel dimensions.")
    for i, day in enumerate(manifest["dates"]):
        block = counts[i * len(expected) : (i + 1) * len(expected)]
        if (
            any(r["service_date"] != day for r in block)
            or [(int(r["measurement_index"]), channel_key(r)) for r in block]
            != expected
        ):
            raise ValueError(f"Measurement order differs on {day}.")
    # Repeated observations share one daily OD vector and one daily response.
    repeat = np.tile(np.arange(daily.num_measurements), len(manifest["dates"]))
    identity = sha256(
        (daily.mapping_fingerprint + ":" + ",".join(manifest["dates"])).encode()
    ).hexdigest()
    panel_operator = take_rows(daily, repeat, identity)
    return WeekdayPanel(
        manifest,
        layout,
        features,
        panel_operator,
        od_index,
        counts,
        np.array([float(r["value"]) for r in counts]),
        np.array([r["service_date"] for r in counts]),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "raw_data")
    parser.add_argument("--prepared-dir", type=Path, default=ROOT / "prepared_data")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_MAPPING)
    opts = parser.parse_args()
    prepare(opts.raw_dir, opts.prepared_dir, opts.output_dir)
