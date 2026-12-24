"""Link an annotated event actor to jersey evidence within one camera window."""

import math
import re

from .rebounds import attribute_rebounds, validate_event


def track_at_actor(window, actor):
    """Return a track only when one box covers the actor at the nearest sample."""
    when, x, y = (actor.get(key) for key in ("time", "x", "y"))
    if not all(type(value) in (float, int) and math.isfinite(value) for value in (when, x, y)):
        raise ValueError("An actor needs finite time, x, and y fields.")
    if not 0 <= x <= 1 or not 0 <= y <= 1:
        raise ValueError("Actor x and y must be normalized to the full frame.")
    start, end = window["interval"]
    if not start <= when < end:
        return None, "Actor outside tracked window"
    width, height = window["frame_size"]
    samples = [
        (abs(observation["time"] - when), track, observation)
        for track in window["tracks"] for observation in track["observations"]
        if abs(observation["time"] - when) <= 0.12
    ]
    closest = min((delta for delta, _, _ in samples), default=math.inf)
    matches = []
    for delta, track, observation in samples:
        left, top, right, bottom = observation["bbox"]
        if abs(delta - closest) < 1e-7 and left <= x * width <= right and top <= y * height <= bottom:
            matches.append(track)
    if len(matches) == 1:
        return matches[0], None
    if matches:
        return None, "Multiple player boxes at actor location"
    return None, "No player box at actor location"


def link_player_events(events, track_windows):
    """Resolve actor anchors while withholding unconfirmed jersey reads from totals."""
    if not isinstance(events, list):
        raise ValueError("Player events must be a JSON array.")
    resolved = []
    evidence = []
    for index, event in enumerate(events, start=1):
        validate_event(event, index)
        actor = event.get("actor")
        if actor is None:
            resolved.append(event)
            continue
        if not isinstance(actor, dict) or not isinstance(actor.get("track_set"), str):
            raise ValueError(f"Event {index} needs an actor with a track_set.")
        name = actor["track_set"]
        if name not in track_windows:
            raise ValueError(f"Unknown track set {name!r} at event {index}.")
        window = track_windows[name]
        start, end = window["interval"]
        if start <= event["time"] < end:
            track, note = track_at_actor(window, actor)
        else:
            track, note = None, "Event outside tracked window"
        row = {key: event[key] for key in ("time", "kind", "period")}
        row["result"] = event.get("result")
        row["attempt_points"] = event.get("attempt_points")
        row["jersey"] = None
        if track:
            color, number = track.get("team"), track.get("jersey_number")
            if "ocr_candidate" in track:
                candidate = track["ocr_candidate"]
                row["model_number"] = candidate if isinstance(candidate, str) and re.fullmatch(r"[0-9]{1,2}", candidate) else None
            if color and isinstance(number, str) and re.fullmatch(r"[0-9]{1,2}", number):
                row["jersey"] = f"{color} #{number}"
                if event.get("team") not in (None, color) or event.get("player") not in (None, number):
                    note = "Track conflicts with the supplied player"
                elif track.get("number_source") == "manual_anchor":
                    event = {**event, "team": color, "player": number}
                    note = "Jersey verified on source footage"
                else:
                    note = "Proposed jersey · needs confirmation"
            else:
                note = "Track found · jersey unread"
        row["evidence"] = note
        evidence.append(row)
        resolved.append(event)
    if evidence:
        rebounds = {(event["period"], event["time"]): event["type"] for event in attribute_rebounds(resolved)
                    if event["player"] is not None}
        for row in evidence:
            if row["kind"] == "control":
                row["rebound"] = rebounds.get((row["period"], row["time"]))
    return resolved, evidence
