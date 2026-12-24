"""Infer post-miss ball custody from machine ball and player observations.

The diagnostic mode accepts reviewed miss times to isolate custody. In automatic
mode, the upstream input must supply detected missed shots. Neither mode takes
reviewed player identities or actor locations.
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import math
from pathlib import Path

from .courtvision import rim_at


@dataclass(frozen=True)
class Ball:
    time: float
    x: float
    y: float
    confidence: float


@dataclass(frozen=True)
class Player:
    track_id: int
    box: tuple
    team: str | None
    number: str | None

    @property
    def height(self):
        return self.box[3] - self.box[1]


def trace_samples(diagnostics, calibration, frame_size):
    """Decode ball positions to the full-frame pixel space used by player tracks."""
    width, height = frame_size
    anchors_by_interval = {(s["start"], s["end"]): s["anchors"] for s in calibration["spans"]}
    for span in diagnostics["spans"]:
        anchors = anchors_by_interval.get((span["start"], span["end"]))
        if anchors is None:
            raise ValueError("Ball diagnostics and rim calibration intervals must match.")
        if "tracking" not in span:
            raise ValueError("Run the ball detector with --trace-tracking first.")
        for sample in span["tracking"]["samples"]:
            when = sample["time"]
            x, y, w = rim_at(anchors, when, width, height)
            yield when, [Ball(when, x + w * p["x"], y + w * p["y"], p["confidence"])
                         for p in sample["detections"]]


def player_samples(track_set):
    timeline = defaultdict(list)
    for track in track_set["tracks"]:
        source = track.get("number_source")
        if source == "manual_anchor" or track.get("number_anchor"):
            raise ValueError("Use raw machine player tracks without reviewed anchors.")
        number = track.get("jersey_number") if source in {"automatic", "machine", "model"} else None
        for observation in track["observations"]:
            timeline[observation["time"]].append(Player(
                track["track_id"], tuple(observation["bbox"]), track.get("team"), number,
            ))
    return timeline


def relative(ball, player):
    x1, y1, x2, y2 = player.box
    return (ball.x - x1) / (x2 - x1), (ball.y - y1) / (y2 - y1)


def unique_contact(ball, players):
    matches = []
    for player in players:
        rx, ry = relative(ball, player)
        if -.08 <= rx <= 1.08 and -.16 <= ry <= .65:
            matches.append(player)
    return matches[0] if len(matches) == 1 else None


def has_free_approach(ball, player, earlier_samples):
    """Require a nearby incoming observation outside the core upper-body box."""
    for when, candidates in reversed(earlier_samples):
        if ball.time - when > .34:
            break
        for earlier in candidates:
            dx, dy = ball.x - earlier.x, ball.y - earlier.y
            move = math.hypot(dx, dy)
            rx, ry = relative(earlier, player)
            if (earlier.confidence >= .15 and .10 * player.height <= move <= .70 * player.height
                    and dy >= .065 * player.height and (ry <= .06 or not 0 <= rx <= 1)):
                return True
    return False


def infer_custody(samples, timeline):
    """Find a moving approach followed by repeated, unique upper-body contact."""
    times = sorted(timeline)
    active = {}
    earlier = []
    for when, detections in samples:
        if not times:
            break
        closest = min(times, key=lambda t: abs(t - when))
        players = timeline[closest] if abs(closest - when) <= .055 else ()
        votes = {}
        for ball in sorted(detections, key=lambda p: p.confidence, reverse=True):
            if ball.confidence < .35:
                continue
            player = unique_contact(ball, players)
            if player is not None and player.track_id not in votes:
                votes[player.track_id] = (ball, player)
        for track_id, (ball, player) in votes.items():
            run = active.get(track_id)
            if run and when - run[-1][0].time > .16:
                run = None
                del active[track_id]
            if run is None and has_free_approach(ball, player, earlier):
                run = active.setdefault(track_id, [])
            if run is None:
                continue
            if run:
                last_ball, last_player = run[-1]
                rx, ry = relative(ball, player)
                lx, ly = relative(last_ball, last_player)
                if abs(rx - lx) > .45 or abs(ry - ly) > .28:
                    del active[track_id]
                    continue
            run.append((ball, player))
            if len(run) >= 3 and when - run[0][0].time >= .12:
                first_ball, first_player = run[0]
                # If a competing player has mostly the same support, abstain.
                if any(len(other) >= 2 for key, other in active.items()
                       if key != track_id and when - other[-1][0].time <= .15):
                    continue
                return {
                    "time": round(first_ball.time, 3), "confirmed_at": round(when, 3),
                    "kind": "control", "track_id": track_id,
                    "team": first_player.team, "player": first_player.number,
                    "supporting_frames": len(run),
                    "evidence": "automatically associated ball and player tracks",
                }
        earlier.append((when, detections))
    return None


def color_from_raised_arm_track(capture, track_set, track_id, when):
    """Read fabric lower in the person box when raised arms shift its top."""
    import cv2
    import numpy as np

    fps = capture.get(cv2.CAP_PROP_FPS)
    track = next(t for t in track_set["tracks"] if t["track_id"] == track_id)
    votes = Counter()
    frame_count = 0
    for observation in track["observations"]:
        if not when - .10 <= observation["time"] <= when + .75:
            continue
        capture.set(cv2.CAP_PROP_POS_FRAMES, round(observation["time"] * fps))
        ok, frame = capture.read()
        if not ok:
            continue
        x1, y1, x2, y2 = observation["bbox"]
        w, h = x2 - x1, y2 - y1
        # A narrower band further below the top favors torso fabric over arms.
        crop = frame[y1 + round(.38 * h):y1 + round(.62 * h),
                     x1 + round(.26 * w):x1 + round(.74 * w)]
        if not crop.size:
            continue
        frame_count += 1
        hue, sat, value = np.moveaxis(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV), 2, 0)
        # Limit saturation and brightness to reject brightly painted blue keys.
        blue = ((hue >= 94) & (hue <= 139) & (sat >= 50) & (sat < 175) &
                (value >= 37) & (value < 180)).mean()
        white = ((sat <= 63) & (value >= 155)).mean()
        if blue >= .36 and blue - white >= .23:
            votes["Blue"] += 1
        if white >= .43 and white - blue >= .23:
            votes["White"] += 1
    if not votes:
        return None
    color, count = votes.most_common(1)[0]
    return color if count >= 3 and count / frame_count >= .50 and count / sum(votes.values()) >= .80 else None


def evaluate_misses(misses, samples, track_sets, capture=None):
    events, decisions = [], []
    for index, miss in enumerate(misses):
        when = miss["time"]
        window = next((t for t in track_sets if t["interval"][0] <= when < t["interval"][1]), None)
        event = None
        if window is not None:
            end = min(when + 1.9, window["interval"][1])
            if index + 1 < len(misses):
                end = min(end, misses[index + 1]["time"])
            event = infer_custody([(t, points) for t, points in samples if when <= t < end],
                                  player_samples(window))
        decision = {"shot_time": when, "status": "associated" if event else "unresolved"}
        if miss.get("result"):
            decision["shot_result"] = miss["result"]
        if event is not None:
            event["shot_time"] = when
            if miss.get("result"):
                event["shot_result"] = miss["result"]
            if event["team"]:
                event["team_source"] = "automated player track color"
            elif capture is not None:
                event["team"] = color_from_raised_arm_track(capture, window, event["track_id"], event["time"])
                if event["team"]:
                    event["team_source"] = "consensus in lower torso band"
            if miss.get("result") == "missed" and miss.get("team") and event["team"]:
                event["kind"] = "rebound"
                event["result"] = "offensive" if miss["team"] == event["team"] else "defensive"
            events.append(event)
            decision["track_id"] = event["track_id"]
        decisions.append(decision)
    return events, decisions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("diagnostics", type=Path)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("tracks", nargs="+", type=Path)
    parser.add_argument("--video", type=Path, help="Optional source clip for fallback team-color evidence.")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--model-shots", type=Path,
                        help="Automatic shot JSON array or detector diagnostics containing events.")
    inputs.add_argument("--probe-miss", type=float, action="append",
                        help="Known miss time for a conditional diagnostic only. Repeatable.")
    parser.add_argument("--include-unresolved-shots", action="store_true",
                        help="Look for generic control after machine shots with an unknown outcome.")
    args = parser.parse_args()
    if args.include_unresolved_shots and not args.model_shots:
        parser.error("--include-unresolved-shots requires --model-shots.")
    try:
        diagnostics = json.loads(args.diagnostics.read_text())
        calibration = json.loads(args.calibration.read_text())
        track_sets = [json.loads(path.read_text()) for path in args.tracks]
        size = track_sets[0]["frame_size"]
        if any(t["frame_size"] != size or t["video"] != track_sets[0]["video"] for t in track_sets):
            raise ValueError("Player track inputs must use the same video and frame size.")
        # Validate that raw machine tracks are supplied even when there are no misses.
        for track_set in track_sets:
            player_samples(track_set)
        if args.model_shots:
            data = json.loads(args.model_shots.read_text())
            if not isinstance(data, dict) or (
                data.get("source") != "automatic"
                and not ("spans" in data and "source" not in data)
            ):
                raise ValueError(
                    "Use detector diagnostics or shot JSON explicitly marked source='automatic'."
                )
            shots = data["events"]
            outcomes = {"missed", "unknown"} if args.include_unresolved_shots else {"missed"}
            misses = [s for s in shots if s.get("kind", "shot") == "shot" and s.get("result") in outcomes]
            source = "automatic"
        else:
            misses = [{"time": time} for time in args.probe_miss]
            source = "conditional_shot_diagnostic"
        if any(type(s["time"]) not in (float, int) or not math.isfinite(s["time"]) or s["time"] < 0
               for s in misses):
            raise ValueError("Miss times must be finite nonnegative video timestamps.")
        misses.sort(key=lambda s: s["time"])
        capture = None
        if args.video is not None:
            import cv2

            if args.video.name != track_sets[0]["video"]:
                raise ValueError("The source clip must match the clip used to produce player tracks.")
            capture = cv2.VideoCapture(str(args.video))
            if not capture.isOpened() or capture.get(cv2.CAP_PROP_FPS) <= 0:
                raise ValueError("Cannot decode the specified source video.")
        try:
            events, decisions = evaluate_misses(
                misses, list(trace_samples(diagnostics, calibration, size)), track_sets, capture,
            )
        finally:
            if capture is not None:
                capture.release()
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps({"source": source, "events": events, "decisions": decisions}, indent=2))


if __name__ == "__main__":
    main()
