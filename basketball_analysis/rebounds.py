"""Attribute rebounds from annotated game events.

Pass a JSON array to `python -m basketball_analysis.rebounds events.json` or call
`attribute_rebounds(events)`. Each event has:

- time: elapsed video seconds, in nondecreasing order.
- period: positive period number, also in nondecreasing order. For events
  sharing a timestamp, list them in the order they occurred.
- kind: "shot", "control", "dead_ball", or "pass".
- team and player: identifiers for the shooter, the player gaining control,
  or the passer. Use null for an unidentified team or player.
- result (shot only): "made", "missed", or "unknown".
- receiver (optional, pass only): identifier for the player receiving the pass.

A control event means a player or team secured live possession. Emit it when
control is gained, including when the shooting team recovers its own miss.
Touches and deflections do not establish control. Emit a dead_ball event when
play stops, including after a missed free throw that cannot be rebounded.
Passes are accepted for use in the same event log.
"""

import argparse
import json
import math
from pathlib import Path


KINDS = {"shot", "control", "dead_ball", "pass"}


def validate_event(event, index):
    """Validate the fields needed by rebound attribution."""
    if not isinstance(event, dict):
        raise ValueError(f"Event {index} must be an object.")

    time, period, kind = event.get("time"), event.get("period"), event.get("kind")
    if type(time) not in (int, float) or not math.isfinite(time) or time < 0:
        raise ValueError(f"Event {index} needs a finite, nonnegative video time.")
    if type(period) is not int or period < 1:
        raise ValueError(f"Event {index} needs a positive integer period.")
    if not isinstance(kind, str) or kind not in KINDS:
        raise ValueError(f"Event {index} has an invalid kind.")
    if kind == "shot" and event.get("result") not in ("made", "missed", "unknown"):
        raise ValueError(f"Event {index} needs a made, missed, or unknown shot result.")
    for field in ("team", "player"):
        identifier = event.get(field)
        if identifier is not None and (not isinstance(identifier, str) or not identifier.strip()):
            raise ValueError(f"Event {index} has an invalid {field} identifier.")


def attribute_rebounds(events):
    """Return observed rebounds in event order.

    Unknown shot outcomes supersede a pending miss. If either team is unknown
    when control is gained, that miss cannot yield an offensive or defensive
    rebound. Known teams with an unidentified rebounder get a null player.
    """
    rebounds = []
    miss = None
    previous_time, previous_period = -1, 0

    for index, event in enumerate(events, start=1):
        validate_event(event, index)
        time, period, kind = event["time"], event["period"], event["kind"]
        if time < previous_time or period < previous_period:
            raise ValueError(f"Event {index} is out of order.")
        if period != previous_period:
            miss = None
        previous_time, previous_period = time, period

        if kind == "shot":
            miss = event if event["result"] == "missed" else None
        elif kind == "dead_ball":
            miss = None
        elif kind == "control" and miss is not None:
            team, shooting_team = event.get("team"), miss.get("team")
            if team is not None and shooting_team is not None:
                rebounds.append({
                    "time": time,
                    "period": period,
                    "team": team,
                    "player": event.get("player"),
                    "type": "offensive" if team == shooting_team else "defensive",
                    "shot_time": miss["time"],
                    "shooting_team": shooting_team,
                    "shooter": miss.get("player"),
                })
            miss = None

    return rebounds


def main():
    parser = argparse.ArgumentParser(description="Attribute rebounds from annotated game events.")
    parser.add_argument("events", type=Path, help="JSON array of shot and possession events")
    args = parser.parse_args()
    try:
        events = json.loads(args.events.read_text(encoding="utf-8-sig"))
        if not isinstance(events, list):
            raise ValueError("Expected a JSON array of events.")
        rebounds = attribute_rebounds(events)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps(rebounds, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
