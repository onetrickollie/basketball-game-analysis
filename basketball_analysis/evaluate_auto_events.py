"""Compare raw automatic basketball events against separately reviewed possessions.

Pass the detector's original events.csv with --shot-csv. For other machine
outputs, --predictions accepts a JSON object with source set to automatic
and an events array. Each event needs time and kind (shot or rebound).
Optional fields are result, attempt_points, team, and player. Missing or
"unknown" fields mean that the detector did not resolve that attribute.
Optional control rows are reported separately as unclassified custody.
The caller must preserve provenance when exporting predictions.
"""
import argparse
import csv
import json
import math
from pathlib import Path

from .evaluate import match, ratio

KINDS = {"shot": {"made", "missed"}, "rebound": {"offensive", "defensive"}}
ATTRIBUTES = ("result", "attempt_points", "team", "player")
CSV_FIELDS = {"time", "result", "span", "reason", "clip"}
HUMAN_FIELDS = {"actor", "manual_anchor", "number_anchor", "reviewed", "hand_labeled"}


def seconds(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError("Times must be finite, nonnegative video seconds.")
    return float(value)


def read_events(rows, automatic=False):
    if not isinstance(rows, list):
        raise ValueError("An events array is required.")
    events = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each event must be an object.")
        if automatic and (HUMAN_FIELDS.intersection(row) or row.get("source", "automatic") != "automatic"):
            raise ValueError("Automatic inputs cannot contain human event annotations.")
        kind = row["kind"]
        if not isinstance(kind, str) or (kind not in KINDS and not (automatic and kind == "control")):
            raise ValueError(f"Unsupported event kind: {kind!r}")
        event = {"time": seconds(row["time"]), "kind": kind}
        for name in ATTRIBUTES:
            value = row.get(name)
            if isinstance(value, str):
                value = None if value.strip().lower() in ("", "unknown", "unresolved") else value.strip()
            if value is not None:
                if name == "result" and (not isinstance(value, str) or value not in KINDS.get(kind, ())):
                    raise ValueError(f"Invalid {kind} result: {value!r}")
                if name == "attempt_points" and (kind != "shot" or type(value) is not int or value not in (1, 2, 3)):
                    raise ValueError("Attempt points must be 1, 2, or 3 on a shot.")
                if name in ("team", "player") and not isinstance(value, str):
                    raise ValueError(f"{name} must be text, or null if unresolved.")
            event[name] = value
        events.append(event)
    return sorted(events, key=lambda row: row["time"])


def read_shot_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        # This is the detector export schema, never a linked player-events table.
        if set(reader.fieldnames or []) != CSV_FIELDS:
            raise ValueError(f"{path} is not a raw detector events.csv export.")
        return read_events([
            {"time": float(row["time"]), "kind": "shot", "result": row["result"]}
            for row in reader
        ], automatic=True)


def read_reference(path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("source") != "manual_reference":
        raise ValueError("Reference JSON must declare source as manual_reference.")
    windows = sorted(tuple(map(seconds, pair)) for pair in payload["reviewed_windows"])
    if not windows or any(start >= end for start, end in windows) or any(
        left[1] > right[0] for left, right in zip(windows, windows[1:])
    ):
        raise ValueError("Reviewed windows must be nonempty, positive-length and non-overlapping.")
    truth = read_events(payload["events"])
    if any(not any(start <= row["time"] < end for start, end in windows) for row in truth):
        raise ValueError("Every reference event must lie in a reviewed window.")
    return payload.get("video"), windows, truth


def field_status(expected, observed):
    if expected is None:
        return "not_labeled"
    if observed is None:
        return "unresolved"
    if isinstance(expected, str) and isinstance(observed, str):
        return "correct" if expected.casefold() == observed.casefold() else "wrong"
    return "correct" if expected == observed else "wrong"


def compare(window, kind, truth, predictions, tolerance):
    def select(rows):
        return [row for row in rows if row["kind"] == kind and window[0] <= row["time"] < window[1]]

    actual, estimated = select(truth), select(predictions)
    pairs = match([(row["time"], None) for row in actual],
                  [(row["time"], None) for row in estimated], tolerance)
    used_actual, used_estimated = {i for i, _ in pairs}, {j for _, j in pairs}
    details = []
    for i, j in pairs:
        expected, observed = actual[i], estimated[j]
        fields = {name: field_status(expected[name], observed[name]) for name in ATTRIBUTES}
        details.append({
            "status": "matched", "reference": expected, "prediction": observed,
            "offset_seconds": round(observed["time"] - expected["time"], 3), "attributes": fields,
        })
    details.extend({"status": "missed", "reference": row} for i, row in enumerate(actual) if i not in used_actual)
    details.extend({"status": "extra", "prediction": row} for j, row in enumerate(estimated) if j not in used_estimated)
    return details


def summarize(details):
    matches = [row for row in details if row["status"] == "matched"]
    references = sum("reference" in row for row in details)
    predictions = sum("prediction" in row for row in details)
    statuses = [set(row["attributes"].values()) for row in matches]
    correct = sum("correct" in status and status <= {"correct", "not_labeled"} for status in statuses)
    return {
        "reference_events": references, "automatic_events": predictions, "matched": len(matches),
        "missed": references - len(matches), "extra": predictions - len(matches),
        "detection_precision": ratio(len(matches), predictions),
        "detection_recall": ratio(len(matches), references),
        "fully_correct": correct,
        "fully_correct_rate": ratio(correct, references),
        "matched_attribute_counts": {
            name: {status: sum(row["attributes"][name] == status for row in matches)
                   for status in ("correct", "wrong", "unresolved", "not_labeled")}
            for name in ATTRIBUTES
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--shot-csv", type=Path, action="append", default=[])
    parser.add_argument("--predictions", type=Path, action="append", default=[])
    parser.add_argument("--within", type=float, default=0.75, help="Timestamp tolerance in video seconds")
    args = parser.parse_args()
    if not math.isfinite(args.within) or args.within <= 0:
        parser.error("--within must be positive and finite.")
    if not args.shot_csv and not args.predictions:
        parser.error("Provide at least one --shot-csv or --predictions file.")
    try:
        video, windows, truth = read_reference(args.reference)
        predictions = [event for path in args.shot_csv for event in read_shot_csv(path)]
        for path in args.predictions:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict) or payload.get("source") != "automatic":
                raise ValueError(f"{path} must declare source as automatic.")
            if video and payload.get("video", video) != video:
                raise ValueError(f"{path} refers to another source video.")
            predictions.extend(read_events(payload["events"], automatic=True))
        predictions.sort(key=lambda row: row["time"])
        per_kind = {kind: [row for window in windows
                           for row in compare(window, kind, truth, predictions, args.within)]
                    for kind in KINDS}
        details = [row for rows in per_kind.values() for row in rows]
        outside = [row for row in predictions if not any(start <= row["time"] < end for start, end in windows)]
        report = {
            "video": video, "reviewed_windows": windows, "timestamp_tolerance_seconds": args.within,
            "prediction_inputs": {"shot_csv": [str(path) for path in args.shot_csv],
                                  "automatic_json": [str(path) for path in args.predictions]},
            "summary": summarize(details),
            "per_kind": {kind: summarize(rows) for kind, rows in per_kind.items()},
            "details": sorted(details, key=lambda row: (row.get("reference") or row["prediction"])["time"]),
            "predictions_outside_reviewed_windows": outside,
            "unscored_automatic_custody": [row for row in predictions if row["kind"] == "control"],
        }
        print(json.dumps(report, indent=2, allow_nan=False))
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
