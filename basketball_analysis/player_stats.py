"""Roll up player-attributed events by jersey color and number."""

import re

from .assists import attribute_assists
from .rebounds import attribute_rebounds


def player_stat_lines(events, jersey_colors=()):
    """Return observed player totals keyed by team color and jersey number.

    Use the event format in rebounds.py, with jersey colors as team identifiers
    and jersey-number strings as player and receiver identifiers. Made shots
    also carry integer points. Use null for an unidentified player or team.
    """
    if not isinstance(events, list):
        raise ValueError("Player events must be a JSON array.")
    rebounds = attribute_rebounds(events)
    teams = {color: {} for color in jersey_colors}
    assist_events = []

    def line(team, number):
        return teams.setdefault(team, {}).setdefault(number, {"points": 0, "rebounds": 0, "assists": 0})

    for index, event in enumerate(events, start=1):
        team = event.get("team")
        player = event.get("player")
        receiver = event.get("receiver") if event["kind"] == "pass" else None
        for number in (player, receiver):
            if number is None:
                continue
            if not isinstance(number, str) or not re.fullmatch(r"[0-9]{1,2}", number):
                raise ValueError(f"Event {index} needs a jersey-number string or null.")
            if team is not None:
                line(team, number)
        if event["kind"] == "shot" and event["result"] == "made":
            points = event.get("points")
            if type(points) is not int or not 1 <= points <= 3:
                raise ValueError(f"Made shot at event {index} needs 1, 2, or 3 points.")
            if team is not None and player is not None:
                line(team, player)["points"] += points
            if points == 1:
                # A made free throw clears any preceding pass.
                assist_events.append({"kind": "dead_ball", "time": event["time"], "period": event["period"]})
                continue
        assist_events.append(event)

    for attributions, stat in ((rebounds, "rebounds"), (attribute_assists(assist_events), "assists")):
        for event in attributions:
            if event["player"] is not None:
                line(event["team"], event["player"])[stat] += 1
    return teams
