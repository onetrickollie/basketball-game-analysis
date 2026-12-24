"""Combine accepted automatic jersey reads from two runs of one frozen timeline."""

import argparse
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from .actor_jersey import enrich_timeline
from .evaluate_auto_events import read_events
from .jersey_consensus import JERSEY_FIELDS


READ_FIELDS = JERSEY_FIELDS | {"jersey_readers", "jersey_resolution_reason", "jersey_merge_reads"}


def frozen_record(record, excluded):
    return {key: value for key, value in record.items() if key not in excluded}


def merge_records(raw, first, second):
    for rows in (raw, first, second):
        read_events(rows, automatic=True)
    output = []
    for event, first_read, second_read in zip(raw, first, second, strict=True):
        frozen = frozen_record(event, READ_FIELDS)
        if event.get("player") is not None or any(
            frozen_record(read, READ_FIELDS) != frozen for read in (first_read, second_read)
        ):
            raise ValueError("Both jersey runs must preserve every raw possession event and its team and track.")
        track = event.get("track_id")
        numbers = []
        for read in (first_read, second_read):
            linked = read.get("jersey_track")
            number = read.get("player")
            if linked is not None and linked != track:
                raise ValueError("A jersey read refers to a different player track.")
            if number is not None and (track is None or linked != track
                                       or read.get("jersey_number_source") != "automatic"
                                       or not re.fullmatch(r"[0-9]{1,2}", number)):
                raise ValueError("A jersey number must be accepted automatically on the original player track.")
            numbers.append(number)
        accepted = set(number for number in numbers if number is not None)
        number = next(iter(accepted)) if len(accepted) == 1 else None
        if len(accepted) > 1:
            reason = "accepted run reads disagree"
        elif number is None:
            reason = "both runs left the jersey unresolved"
        elif numbers[0] == numbers[1]:
            reason = "accepted run reads agree"
        else:
            reason = "one run accepted the jersey"
        output.append({**event, "player": number, "jersey_track": track,
                       "jersey_number_source": "automatic" if number else "unresolved",
                       "jersey_resolution_reason": reason, "jersey_merge_reads": numbers})
    return output


def merge(timeline, first, second):
    if any(group.get("video") != timeline.get("video") or any(
        track.get("number_anchor") or track.get("number_source") == "manual_anchor" or track.get("jersey_number")
        for track in group["tracks"]
    ) for group in timeline["track_sets"]):
        raise ValueError("The raw timeline must use the original automatic player tracks without jersey anchors.")
    if any(phase.get("player") is not None for phase in timeline.get("phases", [])):
        raise ValueError("The raw timeline must precede jersey recognition.")
    raw_phases = [frozen_record(row, {"player"}) for row in timeline.get("phases", [])]
    for report in (timeline, first, second):
        if report.get("source") != "automatic" or report.get("video") != timeline.get("video"):
            raise ValueError("Use the same automatic timeline and video for both jersey runs.")
        if (any(report.get(key) != timeline.get(key) for key in ("frame_size", "track_sets", "decisions"))
                or [frozen_record(row, {"player"}) for row in report.get("phases", [])] != raw_phases):
            raise ValueError("Both jersey runs must preserve the raw track sets, decisions, and phases.")
    events = merge_records(timeline["events"], first["events"], second["events"])
    if any("controls" in report for report in (timeline, first, second)):
        controls = merge_records(timeline["controls"], first["controls"], second["controls"])
        timeline = {**timeline, "controls": controls}
    return enrich_timeline(timeline, events)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("timeline", type=Path)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    inputs = (args.timeline, args.first, args.second)
    try:
        if args.out.resolve() in {path.resolve() for path in inputs}:
            raise ValueError("Save the combined run to a separate output path.")
        payloads = [json.loads(path.read_text(encoding="utf-8")) for path in inputs]
        result = merge(*payloads)
        result["jersey_merge_runs"] = [str(path) for path in inputs[1:]]
        with NamedTemporaryFile(mode="w", dir=args.out.parent, encoding="utf-8", delete=False) as output:
            pending = Path(output.name)
            try:
                json.dump(result, output, indent=2, allow_nan=False)
                output.write("\n")
                output.flush()
                pending.replace(args.out)
            finally:
                pending.unlink(missing_ok=True)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
