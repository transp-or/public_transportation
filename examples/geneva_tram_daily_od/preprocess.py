"""Prepare the fixed 2 June 2026 Geneva tram example from its archived inputs."""

import argparse
from collections import Counter, defaultdict
import csv
from decimal import Decimal
import hashlib
import io
import json
from pathlib import Path
import re
from shutil import copyfile
from tempfile import TemporaryDirectory
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parent
DATE = "2026-06-02"
GTFS_DATE = DATE.replace("-", "")
LINES = ("12", "14", "18")
ARCHIVE = "mdb-2898-202605290027.zip"
COUNTS = "tpg-counts-20260602.csv"
REGISTER = "tpg-stops.csv"
CHECKSUMS = {
    COUNTS: "11f7a72a4b64956aeae94947b541b01e7659e42fbd082b068dd1a8731e50ba91",
    REGISTER: "b7c2ec20083a80478b8c0a8f00ac4b798f1c0db63f557cb9e977e8e5c62566a9",
}
ARCHIVE_SHA256 = "c6f06bdad9f20349ed08b45daf2ff6114f116a3c231afdd48abe80608382c5dd"
GTFS_CHECKSUMS = {
    "agency.txt": "1c78a543009de8fbdabfccec5c67fa3ffe6a3a767843942c2a21bbf4187c7c69",
    "calendar_dates.txt": "fc9f132d3ef616ca2e90d452492b3618bfafdad2dafc42c948f5833d7ddcd59e",
    "routes.txt": "ecb5e500c5014bf9729f2b5282bdc885414a231d213643c78a4e009e422cd224",
    "stop_times.txt": "9f7d6c7c14e4831d365d83d96f7e9fab72020766f618b0c8124a5ba0cf6ee3d7",
    "stops.txt": "2bbc2268e32b4dda173636ef0fd0f7f9a94ecdad3f4070dab7d900a278749a0f",
    "transfers.txt": "877b8b4dda423323f3313c01df90925f55b17cb456efb0db1cd0b0ead489ae69",
    "trips.txt": "e013a59ccdc2d8afe22146ea1ec7823c3f7e73cdd0393baf1ed8910c974b49f2",
}
UNSCHEDULED_DEPOTS = {("12", "DB00"), ("18", "DE00")}


def verify_checksum(path, expected):
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path}: expected {expected}, got {actual}.")


def gtfs_rows(archive, name):
    with io.TextIOWrapper(archive.open(f"{name}.txt"), encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def tpg_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream, delimiter=";")


def write_rows(path, rows):
    rows = iter(rows)
    first = next(rows)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(first), lineterminator="\n")
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)


def extract_timetable(path, output):
    with ZipFile(path) as archive:
        active = {
            row["service_id"] for row in gtfs_rows(archive, "calendar")
            if row["start_date"] <= GTFS_DATE <= row["end_date"] and row["tuesday"] == "1"
        }
        for row in gtfs_rows(archive, "calendar_dates"):
            if row["date"] == GTFS_DATE:
                if row["exception_type"] == "1":
                    active.add(row["service_id"])
                elif row["exception_type"] == "2":
                    active.discard(row["service_id"])
                else:
                    raise ValueError(f"Unexpected calendar exception: {row}")

        agencies = [r for r in gtfs_rows(archive, "agency") if r["agency_id"] == "881"]
        routes = {
            r["route_id"]: r for r in gtfs_rows(archive, "routes") if r["agency_id"] == "881"
            and r["route_short_name"] in LINES and r["route_type"] == "900"
        }
        trips = {
            r["trip_id"]: r for r in gtfs_rows(archive, "trips")
            if r["route_id"] in routes and r["service_id"] in active
        }
        trip_lines = {tid: routes[t["route_id"]]["route_short_name"] for tid, t in trips.items()}
        if len(agencies) != 1 or set(trip_lines.values()) != set(LINES):
            raise ValueError("The timetable is missing the TPG agency or a selected tram line.")
        if any(r["trip_id"] in trips for r in gtfs_rows(archive, "frequencies")):
            raise ValueError("The extract requires explicit stop times for all selected trips.")

        events = defaultdict(list)
        for row in gtfs_rows(archive, "stop_times"):
            if row["trip_id"] in trips:
                events[row["trip_id"]].append(row)
        if set(events) != set(trips):
            raise ValueError("A selected trip is missing stop times.")
        for trip in events.values():
            trip.sort(key=lambda r: int(r["stop_sequence"]))
        served_ids = {row["stop_id"] for trip in events.values() for row in trip}
        all_stops = {row["stop_id"]: row for row in gtfs_rows(archive, "stops")}
        parents = {all_stops[i]["parent_station"] for i in served_ids}
        stops = {i: all_stops[i] for i in sorted(served_ids | (parents - {""}))}
        transfers = [
            row for row in gtfs_rows(archive, "transfers")
            if row["from_stop_id"] in stops and row["to_stop_id"] in stops
            and all(not row[k] or row[k] in routes for k in ("from_route_id", "to_route_id"))
            and all(not row[k] or row[k] in trips for k in ("from_trip_id", "to_trip_id"))
        ]

    output.mkdir()
    write_rows(output / "agency.txt", agencies)
    write_rows(output / "routes.txt", (routes[i] for i in sorted(routes)))
    write_rows(output / "trips.txt", (trips[i] for i in sorted(trips)))
    write_rows(output / "stop_times.txt", (r for i in sorted(events) for r in events[i]))
    write_rows(output / "stops.txt", stops.values())
    write_rows(output / "calendar_dates.txt", (
        dict(service_id=i, date=GTFS_DATE, exception_type=1)
        for i in sorted({r["service_id"] for r in trips.values()})
    ))
    if transfers:
        write_rows(output / "transfers.txt", transfers)


def read_extracted_timetable(path):
    def rows(name):
        with (path / name).open(encoding="utf-8", newline="") as stream:
            yield from csv.DictReader(stream)

    routes = {r["route_id"]: r["route_short_name"] for r in rows("routes.txt")}
    trip_lines = {r["trip_id"]: routes[r["route_id"]] for r in rows("trips.txt")}
    stops = {r["stop_id"]: r for r in rows("stops.txt")}
    events = defaultdict(list)
    for row in rows("stop_times.txt"):
        events[row["trip_id"]].append(row)
    return stops, events, trip_lines


def match_counts(raw, output, stops, events, trip_lines):
    # The pinned feed encodes the seven-digit DiDok ID as ParentNNNNNNN.
    scheduled_by_didoc = {}
    eligible = defaultdict(Counter)
    for tid, trip in events.items():
        line = trip_lines[tid]
        for i, row in enumerate(trip):
            parent = stops[row["stop_id"]]["parent_station"]
            didoc = re.fullmatch(r"Parent([0-9]{7})", parent)
            if didoc is None:
                raise ValueError(f"Cannot read DiDok from GTFS parent station {parent!r}.")
            scheduled_by_didoc[line, didoc[1]] = parent
            eligible[line, parent]["boarding"] += i < len(trip) - 1 and row["pickup_type"] != "1"
            eligible[line, parent]["alighting"] += i > 0 and row["drop_off_type"] != "1"

    registry = defaultdict(set)
    for row in tpg_rows(raw / REGISTER):
        if row["codedidoc"]:
            registry[row["arretcodelong"]].add(row["codedidoc"])

    channels = {"boarding": "nb_de_montees", "alighting": "nb_de_descentes"}
    grouped = defaultdict(list)
    audit = []
    seen = set()
    excluded = set()
    for row in tpg_rows(raw / COUNTS):
        line, code = row["ligne"], row["arret_code_long"]
        if (row["date"] != DATE or line not in LINES
                or row["donnees_definitives"].lower() != "true" or (line, code) in seen):
            raise ValueError(f"Expected unique final counts for {DATE}; check {line} / {code}.")
        seen.add((line, code))
        values = {kind: Decimal(row[field]) for kind, field in channels.items()}
        if any(not value.is_finite() or value < 0 for value in values.values()):
            raise ValueError(f"Invalid count at {line} / {code}.")
        candidates = {scheduled_by_didoc[line, didoc] for didoc in registry[code]
                      if (line, didoc) in scheduled_by_didoc}
        parent = ""
        if len(candidates) == 1 and (line, code) not in UNSCHEDULED_DEPOTS:
            parent = candidates.pop()
            grouped[line, parent].append((code, values))
            status = "matched"
        elif not candidates and (line, code) in UNSCHEDULED_DEPOTS:
            excluded.add((line, code))
            status = "excluded_unscheduled_depot"
        else:
            raise ValueError(f"Unexpected station match for {line} / {code}: {sorted(candidates)}.")
        audit.append(dict(
            line=line, tpg_stop_code=code, tpg_stop_name=row["arret"],
            didoc="|".join(sorted(registry[code])), gtfs_parent_stop_id=parent,
            status=status, boardings=values["boarding"], alightings=values["alighting"],
        ))
    if excluded != UNSCHEDULED_DEPOTS or grouped.keys() != eligible.keys():
        raise ValueError("Depot exclusions or matched station-line coverage differ from the timetable.")

    measurements = []
    for (line, parent), sources in sorted(grouped.items()):
        for kind in channels:
            value = sum(values[kind] for _, values in sources)
            event_count = eligible[line, parent][kind]
            if value > 0 and event_count == 0:
                raise ValueError(f"Positive {kind} count without eligible events: {line} / {parent}.")
            measurements.append(dict(
                service_date=DATE, line=line, gtfs_parent_stop_id=parent,
                stop_name=stops[parent]["stop_name"], measurement_type=kind, value=value,
                tpg_stop_codes="|".join(sorted(code for code, _ in sources)),
                eligible_scheduled_events=event_count,
            ))
    write_rows(output / "stop_match_audit.csv", sorted(audit, key=lambda r: (r["line"], r["tpg_stop_code"])))
    write_rows(output / "matched_daily_station_counts.csv", measurements)
    return {
        "source_count_rows": dict(Counter(line for line, _ in seen)),
        "excluded_count_rows": len(excluded),
        "matched_station_line_pairs": dict(Counter(line for line, _ in grouped)),
        "matched_measurement_rows": len(measurements),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "raw_data")
    parser.add_argument("--from-national-gtfs", action="store_true",
                        help="rebuild the small extract from the optional national archive in --raw-dir")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "prepared_data",
                        help="directory to create; must not already exist")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if output.exists():
        parser.error(f"output already exists: {output}; choose a new --output-dir")
    try:
        for filename, expected in CHECKSUMS.items():
            verify_checksum(args.raw_dir / filename, expected)
        output.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".geneva-preprocess-", dir=output.parent) as temp:
            staging = Path(temp) / "result"
            staging.mkdir()
            timetable = staging / "gtfs"
            if args.from_national_gtfs:
                archive = args.raw_dir / ARCHIVE
                verify_checksum(archive, ARCHIVE_SHA256)
                extract_timetable(archive, timetable)
                for filename, expected in GTFS_CHECKSUMS.items():
                    verify_checksum(timetable / filename, expected)
            else:
                timetable.mkdir()
                for filename, expected in GTFS_CHECKSUMS.items():
                    copyfile(args.raw_dir / "gtfs" / filename, timetable / filename)
                    verify_checksum(timetable / filename, expected)
            stops, events, trip_lines = read_extracted_timetable(timetable)
            summary = match_counts(args.raw_dir, staging, stops, events, trip_lines)
            summary.update(service_date=DATE, trips_by_line=dict(Counter(trip_lines.values())),
                           stop_time_rows=sum(map(len, events.values())), source_sha256=CHECKSUMS,
                           gtfs_sha256=GTFS_CHECKSUMS,
                           upstream_gtfs_sha256={ARCHIVE: ARCHIVE_SHA256})
            (staging / "summary.json").write_text(
                json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            staging.rename(output)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Preprocessing failed: {error}\n")
    print(f"Prepared {len(trip_lines):,} trips and {summary['matched_measurement_rows']} measurements in {output}")


if __name__ == "__main__":
    main()
