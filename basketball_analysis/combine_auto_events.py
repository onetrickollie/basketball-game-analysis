"""Join machine shot, player, range, and rebound evidence without consuming hand labels."""
import argparse
import json
from pathlib import Path

from .evaluate_auto_events import HUMAN_FIELDS, read_events, seconds


def load(path, video=None):
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("source") != "automatic":
        raise ValueError(f"{path}: expected source=automatic")
    if video is not None and data.get("video", video) != video:
        raise ValueError(f"{path}: source video does not match")
    for row in data["events"]:
        if not isinstance(row, dict) or HUMAN_FIELDS.intersection(row):
            raise ValueError(f"{path}: manual or malformed event")
    return data


def add(row, field, value, stage, provenance):
    if value is None:
        return
    if row.get(field) not in (None, value):
        raise ValueError(f"Conflicting {field} at {row['time']} from {stage}")
    row[field] = value
    provenance[field] = stage


def exact(rows, time, track=None):
    matches = [row for row in rows if abs(seconds(row["time"]) - time) <= .0005
               and (track is None or row.get("track_id") == track)]
    if len(matches) > 1:
        raise ValueError(f"Ambiguous machine stage join at {time}")
    return matches[0] if matches else {}


def combine(shots, shooters, rebounds, ocr, ranges):
    events = []
    for kind, records in (("shot", shots), ("rebound", rebounds)):
        for raw in records:
            if raw.get("kind") != kind:
                raise ValueError(f"Invalid {kind} input at {raw.get('time')}")
            time = seconds(raw["time"])
            row = {"time": time, "kind": kind, "result": raw.get("result")}
            stages = {"result": "shot detection" if kind == "shot" else "ball custody and team comparison"}
            actor = exact(shooters, time) if kind == "shot" else raw
            if kind == "shot" and actor and actor.get("result") != row["result"]:
                raise ValueError(f"Shooter output does not preserve shot result at {time}")
            add(row, "team", actor.get("team"),
                "shooter pose and jersey color" if kind == "shot" else actor.get("team_source", "rebound team"),
                stages)
            track = actor.get("track_id")
            if track is not None:
                row["track_id"] = track
                number = exact(ocr, time, track)
                if number and number.get("team") not in (None, row.get("team")):
                    raise ValueError(f"Jersey output conflicts with actor team at {time}")
                if number.get("jersey_number_source") == "automatic":
                    add(row, "player", number.get("player"), "automatic jersey OCR", stages)
            if kind == "shot":
                shot_range = exact(ranges, time, track)
                add(row, "attempt_points", shot_range.get("attempt_points"), "automatic court geometry", stages)
            row["field_sources"] = stages
            events.append(row)
    read_events(events, automatic=True)
    return sorted(events, key=lambda row: row["time"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shots", type=Path)
    parser.add_argument("--shooters", type=Path, required=True)
    parser.add_argument("--rebounds", type=Path, required=True)
    parser.add_argument("--ocr", type=Path, action="append", default=[])
    parser.add_argument("--range", dest="ranges", type=Path)
    args = parser.parse_args()
    try:
        shots = load(args.shots)
        video = shots["video"]
        shooters = load(args.shooters, video)["events"]
        rebounds = load(args.rebounds, video)["events"]
        ocr = [row for path in args.ocr for row in load(path, video)["events"]]
        ranges = load(args.ranges, video)["events"] if args.ranges else []
        events = combine(shots["events"], shooters, rebounds, ocr, ranges)
        print(json.dumps({"source": "automatic", "video": video, "events": events}, indent=2, allow_nan=False))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
