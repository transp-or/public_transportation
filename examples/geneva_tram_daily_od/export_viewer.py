"""Build or serve the Geneva viewer from the saved five-day fit."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from fit_final import DEFAULT_FIT, MEAN_FLOOR
from fit_gravity import DAY, ROOT, rows, write_rows
from prepare_weekday_mapping import DEFAULT_MAPPING, digest, load_panel, write_json
from preprocess import GTFS_CHECKSUMS, verify_checksum
from viewer_inputs import prepare_query_sources
from public_transportation.inference.gravity import (
    GravityEstimationResult,
    GravityValidationMetadata,
    write_gravity_detailed_report,
    write_gravity_viewer_bundle,
)
from public_transportation.inference.od_parameter_layout import ODParameterLayout

DEFAULT_VIEWER = ROOT / "fit_results" / "viewer-run"
FITTED_RHO = 1.0  # Exact observation scale from fit_final.py.


def network_files(gtfs, output):
    for filename in ("stops.txt", "routes.txt", "trips.txt", "stop_times.txt"):
        verify_checksum(gtfs / filename, GTFS_CHECKSUMS[filename])
    stops = {row["stop_id"]: row for row in rows(gtfs / "stops.txt")}
    routes = {
        row["route_id"]: row["route_short_name"] for row in rows(gtfs / "routes.txt")
    }
    trips = rows(gtfs / "trips.txt")
    trip_lines = {row["trip_id"]: routes[row["route_id"]] for row in trips}
    stop_times = []
    for row in rows(gtfs / "stop_times.txt"):
        stop = stops[row["stop_id"]]
        stop_times.append(
            dict(
                trip_id=row["trip_id"],
                line_id=trip_lines[row["trip_id"]],
                stop_id=stop["parent_station"] or stop["stop_id"],
                stop_sequence=row["stop_sequence"],
            )
        )
    tables = {
        "stops.csv": [
            dict(stop_id=k, name=r["stop_name"], lat=r["stop_lat"], lon=r["stop_lon"])
            for k, r in stops.items()
            if not r["parent_station"]
        ],
        "lines.csv": [
            dict(line_id=line, name=f"Tram {line}")
            for line in sorted(set(routes.values()))
        ],
        "trips.csv": [
            dict(
                trip_id=row["trip_id"],
                line_id=trip_lines[row["trip_id"]],
                direction_id=row["direction_id"],
            )
            for row in trips
        ],
        "stop_times.csv": stop_times,
    }
    for name, records in tables.items():
        write_rows(output / name, records)
    return {name: output / name for name in tables}


def export(fit_dir, mapping_dir, gtfs, output):
    if output.exists():
        raise FileExistsError(output)
    fit_path = fit_dir / "fit_result.json"
    if not fit_path.is_file():
        raise FileNotFoundError(
            f"{fit_path} is missing. Run the current fit_final.py into a fresh directory."
        )
    saved = json.loads(fit_path.read_text(encoding="utf-8"))
    manifest_hash = digest(mapping_dir / "manifest.json")
    if (
        saved["schema_version"] != 1
        or saved["mapping_manifest_sha256"] != manifest_hash
    ):
        raise ValueError("The saved fit does not match the supplied mapping manifest.")
    panel = load_panel(mapping_dir)
    result = GravityEstimationResult.from_dict(saved["result"])
    if not result.success or result.calibration_measurements != len(panel.counts):
        raise ValueError("The viewer requires the converged fit on all five dates.")
    # This example has a fixed unit observation scale and all OD cells free.
    # Validate the fit against the persisted response without opening any routing cache.
    n = len(panel.od_index)
    if tuple(panel.layout.full_to_compact) != tuple(range(n)):
        raise ValueError("Expected the example's all-free canonical OD layout.")
    np.testing.assert_array_equal(result.full_od_demand, result.free_od_demand)
    np.testing.assert_allclose(
        np.maximum(
            np.asarray(panel.operator.matrix) @ result.free_od_demand
            + np.asarray(panel.operator.fixed_measurement_offset),
            MEAN_FLOOR,
        ),
        result.predicted_measurements,
        rtol=1e-10,
        atol=1e-7,
        err_msg="Saved mapping and fitted OD demand do not reproduce the saved counts.",
    )
    layout = ODParameterLayout(
        num_od_total=n,
        od_keys=tuple((r["origin"], r["destination"], DAY) for r in panel.od_index),
        free_od_indices=tuple(range(n)),
        free_baseline_values=(1.0,) * n,
        fixed_od_indices=(),
        fixed_od_values=(),
        fixed_zero_indices=(),
        fixed_positive_indices=(),
    )
    metadata = GravityValidationMetadata(
        len(panel.counts),
        measurement_type=np.array([r["measurement_type"] for r in panel.counts]),
        line=np.array([r["line"] for r in panel.counts]),
        stop=np.array([r["gtfs_parent_stop_id"] for r in panel.counts]),
        time_period=panel.row_dates,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".geneva-tram-viewer-", dir=output.parent) as work:
        root = Path(work)
        run = root / "viewer-run"
        run.mkdir()
        artifact = prepare_query_sources(
            panel, layout, gtfs, run, saved["package_revision"]
        )
        provenance = {
            "artifact_identity_fingerprint": artifact.identity.fingerprint,
            "assignment_fingerprint": panel.operator.assignment_fingerprint,
            "mapping_fingerprint": panel.operator.mapping_fingerprint,
            "canonical_index_fingerprint": artifact.canonical_index.artifact_fingerprint,
            "binding_fingerprint": artifact.canonical_index.binding_fingerprint,
            "compact_layout_fingerprint": panel.layout.fingerprint,
            "od_layout_fingerprint": layout.fingerprint,
            "package_revision": saved["package_revision"],
        }
        fit_hash = digest(fit_path)
        write_json(
            run / "viewer_fit.json",
            {
                **provenance,
                "result": saved["result"],
                "source_fit_sha256": fit_hash,
                "source_mapping_manifest_sha256": manifest_hash,
                "mapping_conversion": "exact nonzero copy of saved fit mapping",
            },
        )
        report = write_gravity_detailed_report(
            result=result,
            observations=panel.observed,
            predicted_measurements=result.predicted_measurements,
            od_layout=layout,
            metadata=metadata,
            likelihood="poisson",
            output_directory=root / "report",
            provenance=provenance,
        )
        bundle = write_gravity_viewer_bundle(
            output_directory=run / "bundle",
            fit_result=result,
            validation_result=report.adequacy,
            report=report,
            network_files=network_files(gtfs, root),
            metadata={
                "time_zone": "Europe/Zurich",
                "source_mapping_manifest_sha256": manifest_hash,
                "source_fit_sha256": fit_hash,
                "calibration_dates": panel.manifest["dates"],
            },
            linear_mapping_artifact=run / "mapping",
            rho=FITTED_RHO,
            default_departure_interval_id=DAY,
        )
        if not bundle.viewer_summary["measurement_od_contributions"]["available"]:
            raise ValueError(
                "The exported bundle has no usable measurement contribution query."
            )
        run.rename(output)
    print(f"Viewer bundle: {output / 'bundle'}")


def serve(output, port):
    from public_transportation.inference.gravity.viewer_query_service import main

    return main(
        [
            "--bundle",
            str(output / "bundle"),
            "--fit-manifest",
            str(output / "viewer_fit.json"),
            "--mapping-artifact",
            str(output / "mapping"),
            "--rho",
            str(FITTED_RHO),
            "--route-choice-query-factory",
            "viewer_inputs:load_route_query",
            "--port",
            str(port),
        ]
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit-dir", type=Path, default=DEFAULT_FIT)
    parser.add_argument("--mapping-dir", type=Path, default=DEFAULT_MAPPING)
    parser.add_argument("--gtfs-dir", type=Path, default=ROOT / "raw_data" / "gtfs")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_VIEWER)
    parser.add_argument(
        "--serve", action="store_true", help="serve the existing viewer run"
    )
    parser.add_argument("--port", type=int, default=8765, help="local port for --serve")
    args = parser.parse_args()
    if args.serve:
        raise SystemExit(serve(args.output_dir, args.port))
    export(args.fit_dir, args.mapping_dir, args.gtfs_dir, args.output_dir)
