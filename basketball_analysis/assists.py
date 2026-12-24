"""Suggest assists from ordered, annotated basketball events.

Use the same event format as rebounds.py. Record a completed pass with its
team, passer (player), and recipient (receiver). For event logs with unknown
pass details, use null for the missing identifier.

A made shot is credited to the most recent completed pass if the recipient
is the shooter, the team matches, and the pass has remained valid. A control
event keeps the pass valid only if it confirms that its recipient has the
ball. Any shot, dead ball, or period transition clears the pass. Incomplete
pass details replace prior pass evidence.

This is a candidate from the event log. Distinguishing a pass that creates a
basket from a subsequent independent play requires richer annotation.
"""

import argparse
import json
from pathlib import Path

from .rebounds import validate_event


def attribute_assists(events):
    """Return assist candidates in shot order."""
    assists = []
    completed_pass = None
    previous_time, previous_period = -1, 0

    for index, event in enumerate(events, start=1):
        validate_event(event, index)
        time, period, kind = event["time"], event["period"], event["kind"]
        if time < previous_time or period < previous_period:
            raise ValueError(f"Event {index} is out of order.")
        if period != previous_period:
            completed_pass = None
        previous_time, previous_period = time, period
        team, player = event.get("team"), event.get("player")

        if kind == "pass":
            receiver = event.get("receiver")
            if receiver is not None and (not isinstance(receiver, str) or not receiver.strip()):
                raise ValueError(f"Event {index} has an invalid receiver identifier.")
            completed_pass = None
            if team is not None and player is not None and receiver is not None and player != receiver:
                completed_pass = event
        elif kind == "dead_ball":
            completed_pass = None
        elif kind == "control" and completed_pass is not None:
            if (team, player) != (completed_pass["team"], completed_pass["receiver"]):
                completed_pass = None
        elif kind == "shot":
            if (completed_pass is not None and event["result"] == "made"
                    and (team, player) == (completed_pass["team"], completed_pass["receiver"])):
                assists.append({
                    "time": time,
                    "period": period,
                    "team": team,
                    "player": completed_pass["player"],
                    "shooter": player,
                    "pass_time": completed_pass["time"],
                })
            completed_pass = None

    return assists


def main():
    parser = argparse.ArgumentParser(description="Suggest assists from annotated game events.")
    parser.add_argument("events", type=Path, help="JSON array of shot and possession events")
    args = parser.parse_args()
    try:
        events = json.loads(args.events.read_text(encoding="utf-8-sig"))
        if not isinstance(events, list):
            raise ValueError("Expected a JSON array of events.")
        assists = attribute_assists(events)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps(assists, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
