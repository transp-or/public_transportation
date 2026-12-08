"""Fit a shared weekday OD pattern and hold out a complete comparable day."""

import argparse
from collections import Counter, defaultdict
from dataclasses import replace
from datetime import date
from decimal import Decimal
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from zipfile import ZipFile

import jax
import jax.numpy as jnp
import numpy as np

from compare_gravity_models import (
    BEL_AIR,
    LIKELIHOODS,
    MINIMUM_TRANSFER_SECONDS,
    ROOT,
    THETA,
    VARIANTS,
    fit_one,
    metrics,
    rows,
    shared_assignment,
    write_rows,
)
from preprocess import (
    ARCHIVE_SHA256,
    CHECKSUMS,
    GTFS_CHECKSUMS,
    gtfs_rows,
    tpg_rows,
    verify_checksum,
)


COUNTS = "tpg-counts-202606-midweek.csv"
COUNTS_HASH = "8ad108f373079469339c3a2a991ffadb16bb1deab531db6e5d4b497827bf246e"
AUDIT = "weekday_schedule.json"
HOLDOUT = "2026-06-23"
UNSCHEDULED_DEPOTS = {("12", "DB00"), ("18", "DE00")}


def trip_signature(trips):
    return sha256("\n".join(sorted(trips)).encode()).hexdigest()


def audit_schedules(archive_path, raw):
    """Use the original immutable feed to verify identical scheduled trip IDs."""
    verify_checksum(archive_path, ARCHIVE_SHA256)
    verify_checksum(raw / COUNTS, COUNTS_HASH)
    dates = sorted({r["date"] for r in tpg_rows(raw / COUNTS)})
    week = (
        "monday",
        "tuesday",
        "wednesday",
        "thursday",
        "friday",
        "saturday",
        "sunday",
    )
    weekday = {d: week[date.fromisoformat(d).weekday()] for d in dates}
    by_gtfs_date = {d.replace("-", ""): d for d in dates}
    active = {d: set() for d in dates}
    with ZipFile(archive_path) as archive:
        for r in gtfs_rows(archive, "calendar"):
            for numeric, d in by_gtfs_date.items():
                if r[weekday[d]] == "1" and r["start_date"] <= numeric <= r["end_date"]:
                    active[d].add(r["service_id"])
        for r in gtfs_rows(archive, "calendar_dates"):
            day = by_gtfs_date.get(r["date"])
            if day is not None:
                if r["exception_type"] == "1":
                    active[day].add(r["service_id"])
                elif r["exception_type"] == "2":
                    active[day].discard(r["service_id"])
                else:
                    raise ValueError(f"Unknown GTFS calendar exception {r}")
        routes = {
            r["route_id"]: r["route_short_name"]
            for r in gtfs_rows(archive, "routes")
            if r["agency_id"] == "881"
            and r["route_short_name"] in {"12", "14", "18"}
            and r["route_type"] == "900"
        }
        trips = {d: {} for d in dates}
        for r in gtfs_rows(archive, "trips"):
            if (line := routes.get(r["route_id"])) is not None:
                for d in dates:
                    if r["service_id"] in active[d]:
                        trips[d][r["trip_id"]] = line
    reference_trips = {r["trip_id"] for r in rows(raw / "gtfs" / "trips.txt")}
    if reference_trips != set(trips["2026-06-02"]):
        raise ValueError(
            "The compact timetable differs from the reference day's active trip IDs."
        )
    return dict(
        archive_sha256=ARCHIVE_SHA256,
        reference_trip_ids_sha256=trip_signature(reference_trips),
        dates={
            d: dict(
                trips_by_line=dict(Counter(trips[d].values())),
                trip_ids_sha256=trip_signature(trips[d]),
                same_trips_as_reference=(set(trips[d]) == reference_trips),
            )
            for d in dates
        },
    )


def channel_key(r):
    return r["line"], r["gtfs_parent_stop_id"], r["measurement_type"]


def write_od_comparison(output, model_names):
    reference = None
    matrices = {}
    for name in model_names:
        fitted = rows(output / name / "od_demand.csv")
        keys = [(r["origin"], r["destination"]) for r in fitted]
        if reference is not None and keys != reference:
            raise ValueError("OD cells differ across the compared fits.")
        reference = keys
        matrices[name] = np.array([float(r["fitted_demand"]) for r in fitted])
    write_rows(
        output / "od_pairwise.csv",
        [
            dict(
                model_a=a,
                model_b=b,
                total_a=x.sum(),
                total_b=y.sum(),
                share_distance=0.5 * np.abs(x / x.sum() - y / y.sum()).sum(),
            )
            for (a, x), (b, y) in combinations(matrices.items(), 2)
        ],
    )


def matched_days(raw, daily_reference):
    verify_checksum(raw / COUNTS, COUNTS_HASH)
    verify_checksum(raw / "tpg-stops.csv", CHECKSUMS["tpg-stops.csv"])
    schedule = json.loads((raw / AUDIT).read_text())
    if schedule["archive_sha256"] != ARCHIVE_SHA256 or schedule[
        "reference_trip_ids_sha256"
    ] != trip_signature(r["trip_id"] for r in rows(raw / "gtfs" / "trips.txt")):
        raise ValueError("Invalid weekday timetable audit.")
    raw_by_date = defaultdict(list)
    for r in tpg_rows(raw / COUNTS):
        raw_by_date[r["date"]].append(r)
    if set(raw_by_date) != set(schedule["dates"]):
        raise ValueError("Missing schedule audit dates.")
    dates, date_audit = [], []
    for d, records in sorted(raw_by_date.items()):
        if d > HOLDOUT:
            reason = "after_holdout_date"
        elif (
            schedule["dates"][d]["trip_ids_sha256"]
            != schedule["reference_trip_ids_sha256"]
        ):
            reason = "different_scheduled_trips"
        elif any(
            r["horaire_type"] != "NORMAL" or r["donnees_definitives"].lower() != "true"
            for r in records
        ):
            reason = "not_final_normal_service"
        else:
            dates.append(d)
            reason = "holdout" if d == HOLDOUT else "calibration"
        date_audit.append(dict(date=d, source_rows=len(records), disposition=reason))
    if dates[-1:] != [HOLDOUT] or len(dates) < 3:
        raise ValueError(
            "Need the designated holdout date and at least two earlier matching dates."
        )
    registry = defaultdict(set)
    for r in tpg_rows(raw / "tpg-stops.csv"):
        if r["codedidoc"]:
            registry[r["arretcodelong"]].add("Parent" + r["codedidoc"])
    reference = {channel_key(r): r for r in daily_reference}
    station_lines = {(line, stop) for line, stop, _ in reference}
    by_date = {}
    for d in dates:
        buckets = defaultdict(dict)
        seen = set()
        for r in raw_by_date[d]:
            line, code = r["ligne"], r["arret_code_long"]
            if (line, code) in seen:
                raise ValueError(f"Duplicate count source: {d} {line} {code}")
            seen.add((line, code))
            if (line, code) in UNSCHEDULED_DEPOTS:
                continue
            possible = {(line, parent) for parent in registry[code]} & station_lines
            if len(possible) != 1:
                raise ValueError(
                    f"Non-unique station match for {d} {line} {code}: {possible}"
                )
            values = [Decimal(r[k]) for k in ("nb_de_montees", "nb_de_descentes")]
            if any(not v.is_finite() or v < 0 for v in values):
                raise ValueError(f"Invalid count at {d} {line} {code}.")
            buckets[possible.pop()][code] = dict(
                zip(("boarding", "alighting"), values, strict=True)
            )
        by_date[d] = buckets

    keep, coverage = set(), []
    for line, parent in sorted(station_lines):
        key = line, parent
        ref = reference[line, parent, "boarding"]
        expected = set(ref["tpg_stop_codes"].split("|"))
        missing = [d for d in dates if set(by_date[d].get(key, {})) != expected]
        if not missing:
            keep.add(key)
        coverage.append(
            dict(
                line=line,
                station=ref["stop_name"],
                stop_id=parent,
                included=not missing,
                coverage_changed_dates="|".join(missing),
            )
        )

    selected = [r for r in daily_reference if channel_key(r)[:2] in keep]
    repeated = []
    for d in dates:
        for row in selected:
            line, parent, kind = channel_key(row)
            matched = by_date[d][line, parent]
            repeated.append(
                dict(row, service_date=d, value=sum(r[kind] for r in matched.values()))
            )
    return dates, selected, repeated, date_audit, coverage


@jax.enable_x64()
def campaign(raw, prepared, output):
    for filename, digest in GTFS_CHECKSUMS.items():
        verify_checksum(prepared / "gtfs" / filename, digest)
    reference = rows(prepared / "matched_daily_station_counts.csv")
    dates, selected, counts, date_audit, coverage = matched_days(raw, reference)
    observed = np.array([float(r["value"]) for r in counts])
    holdout = np.array([r["service_date"] == HOLDOUT for r in counts])
    bel = holdout & np.array([r["gtfs_parent_stop_id"] == BEL_AIR for r in counts])
    print(
        f"Training on {dates[:-1]}, holding out {HOLDOUT}; "
        f"{len(selected)} comparable rows per day",
        flush=True,
    )
    stations, pairs, feasible, layout, features, operator = shared_assignment(
        prepared, reference
    )
    # Replicate the observation rows, not the unknown OD vector. Each day's
    # counts separately enter the likelihood against the same expected mean.
    indices = {channel_key(r): i for i, r in enumerate(reference)}
    selected_indices = np.array([indices[channel_key(r)] for r in selected])
    daily_matrix = operator.matrix[selected_indices]
    stacked = jnp.tile(daily_matrix, (len(dates), 1))
    nonzero = int(np.count_nonzero(np.asarray(daily_matrix))) * len(dates)
    sizes = replace(
        operator.metrics,
        dense_bytes=stacked.nbytes,
        stored_bytes=stacked.nbytes,
        nonzero_entries=nonzero,
        total_entries=stacked.size,
        density=nonzero / stacked.size,
    )
    fingerprint = sha256(
        (operator.mapping_fingerprint + ":" + ",".join(dates)).encode()
        + selected_indices.astype("<i8").tobytes()
    ).hexdigest()
    operator = replace(
        operator,
        matrix=stacked,
        num_measurements=len(counts),
        metrics=sizes,
        mapping_fingerprint=fingerprint,
        fixed_measurement_offset=jnp.tile(
            operator.fixed_measurement_offset[selected_indices], len(dates)
        ),
    )
    output.mkdir(parents=True)
    write_rows(output / "date_selection.csv", date_audit)
    write_rows(output / "count_coverage.csv", coverage)
    typical_counts = observed.reshape(len(dates), len(selected))[:-1].mean(axis=0)
    design = dict(
        calibration_dates=dates[:-1],
        holdout_date=HOLDOUT,
        rows_per_date=len(selected),
        held_out_bel_air_rows=int(bel.sum()),
        source_counts_sha256=COUNTS_HASH,
        assignment_fingerprint=operator.assignment_fingerprint,
        routing_theta=THETA,
        minimum_transfer_seconds=MINIMUM_TRANSFER_SECONDS,
        training_mean_benchmark=metrics(observed[holdout], typical_counts),
    )
    (output / "design.json").write_text(
        json.dumps(design, indent=2, allow_nan=False) + "\n"
    )
    summaries = []
    for variant in VARIANTS:
        for family in LIKELIHOODS:
            name = f"{variant}_{family}"
            summary, _ = fit_one(
                variant,
                family,
                stations,
                pairs,
                feasible,
                layout,
                features,
                operator,
                counts,
                observed,
                holdout,
                bel,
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
                nb_size=s["negative_binomial_size"],
                daily_od=s["od_total"],
                **{
                    f"{group}_{k}": v
                    for group in ("holdout", "calibration", "bel_air")
                    for k, v in s[group].items()
                },
            )
            for s in summaries
        ],
    )
    write_od_comparison(output, [s["model"] for s in summaries])
    return all(s["success"] for s in summaries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "raw_data")
    parser.add_argument("--prepared-dir", type=Path, default=ROOT / "prepared_data")
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "fit_results" / "weekday-comparison"
    )
    parser.add_argument(
        "--audit-national-gtfs",
        type=Path,
        help="print schedule audit JSON and exit, without fitting",
    )
    parser.add_argument(
        "--audit-output", type=Path, help="optional JSON path for the audit"
    )
    args = parser.parse_args()
    if args.audit_national_gtfs:
        payload = (
            json.dumps(
                audit_schedules(args.audit_national_gtfs, args.raw_dir),
                indent=2,
                sort_keys=True,
            )
            + "\n"
        )
        if args.audit_output:
            with args.audit_output.open("x", encoding="utf-8") as stream:
                stream.write(payload)
        else:
            print(payload, end="")
    elif args.output_dir.exists():
        parser.error("The output directory already exists.")
    else:
        raise SystemExit(
            0 if campaign(args.raw_dir, args.prepared_dir, args.output_dir) else 1
        )
