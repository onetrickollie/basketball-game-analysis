"""Link automatic shots, player tracks and observed post-shot ball control.

Times are relative to the supplied video. Player tracks are scoped to a stable
camera segment, so an identifier does not imply a cross-cut identity.
"""
import argparse
from bisect import bisect_left
from collections import Counter
import json
import math
from pathlib import Path
from statistics import median

from .courtvision import LocalBasketballDetector, Point, read_spans, rim_at
from .shooter_attribution import (
    find_launch_ball,
    fit_approach,
    identify_shooter,
    pose_observations,
    scan_frame_window,
    stitch_poses,
    torso_team,
)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def ball_tracks(span):
    return [
        [Point(**point) for point in track["points"]]
        for track in span["tracking"]["tracks"]
    ]


def rim_deflections(tracks):
    """Recognize an observed near-rim approach and a distinct reversal beside it."""
    for incoming_index, track in enumerate(tracks):
        for index, arrival in enumerate(track):
            when = arrival.time
            if math.hypot(arrival.x, arrival.y) > .72 or arrival.y > .15:
                continue
            before = [p for p in track[:index] if when - .45 <= p.time and p.confidence >= .35]
            if len(before) < 6 or before[-1].y - before[0].y < .65:
                continue
            if (before[0].y > -1.20 or when - before[-1].time > .22
                    or abs(arrival.x - before[0].x) < 1.70):
                continue
            direction = -1 if arrival.x < before[0].x else 1
            for outgoing_index, outgoing in enumerate(tracks):
                after = [p for p in outgoing if when < p.time <= when + .85 and p.confidence >= .30]
                if len(after) < 8:
                    continue
                start = after[0]
                if start.time - when > .30 or math.hypot(start.x - arrival.x, start.y - arrival.y) > 1.15:
                    continue
                side = [p for p in after if p.x * direction <= -.80 and p.y >= -.28]
                if len(side) < 4 or side[-1].time - side[0].time < .07:
                    continue
                if (side[0].x - start.x) * direction > -.65:
                    continue
                if any(b.time - a.time > .15 for a, b in zip(after, after[1:])):
                    continue
                if any(.20 <= p.y <= 1.45 and abs(p.x) <= .35
                       for other in tracks for p in other
                       if when < p.time <= side[0].time and p.confidence >= .50):
                    continue
                yield when, incoming_index, outgoing_index, before + [arrival] + after
                break


def detected_shots(diagnostics):
    """Preserve detector calls, adding only unambiguous observed side exits."""
    events = [{**event, "kind": "shot", "detection_source": "rim detector"}
              for event in diagnostics["events"]]
    for span_number, span in enumerate(diagnostics["spans"], 1):
        tracks = ball_tracks(span)
        for when, incoming, outgoing, evidence in rim_deflections(tracks):
            nearby = [event for event in events if abs(event["time"] - when) < 1.0]
            unresolved = [event for event in nearby if event["result"] == "unknown"
                          and event["span"] == span_number and abs(event["time"] - when) <= .20]
            evidence_fields = {
                "kind": "shot", "result": "missed", "span": span_number,
                "reason": "Observed rim approach followed by horizontal reversal and descent beside the rim.",
                "detection_source": "connected rim deflection",
                "incoming_ball_track": incoming, "outgoing_ball_track": outgoing,
                "deflection_time": round(when, 3), "trace": [vars(point) for point in evidence],
            }
            if len(unresolved) == 1 and len(nearby) == 1:
                unresolved[0].update(evidence_fields, original_shot_result="unknown")
            elif nearby:
                continue
            else:
                events.append({"time": round(when, 3), **evidence_fields})
    return sorted(events, key=lambda event: event["time"])


def sample_window(capture, fps, start, stop, rate):
    import cv2
    import numpy as np

    capture.set(cv2.CAP_PROP_POS_FRAMES, math.ceil(start * fps))
    interval_frame = math.ceil(start * fps)
    next_sample = start
    last_small = None
    frames = []
    for index in range(interval_frame, math.ceil(stop * fps)):
        when = index / fps
        if not capture.grab():
            break
        if when < next_sample - 1e-6:
            continue
        while next_sample <= when + 1e-6:
            next_sample += 1 / rate
        ok, frame = capture.retrieve()
        if not ok:
            break
        small = cv2.resize(frame, (64, 36)).astype(np.float32)
        if last_small is not None and np.mean(abs(small - last_small)) > 43:
            return frames, when
        last_small = small
        frames.append((when, frame))
    return frames, None


def on_playing_surface(frame, box, joints):
    """Screen out people with feet off the visible hardwood or painted court."""
    import cv2
    import numpy as np

    height, width = frame.shape[:2]
    ankles = [joint for joint in joints[15:17] if joint[2] >= .42]
    if not ankles:
        return False
    player_height = box[3] - box[1]
    if not .065 * height <= player_height <= .58 * height:
        return False
    center = sum(p[0] for p in ankles) / len(ankles)
    bottom = max(p[1] for p in ankles)
    half_width = round(.25 * player_height)
    left, right = max(0, round(center) - half_width), min(width, round(center) + half_width)
    top, stop = max(0, round(bottom - .02 * player_height)), min(height, round(bottom + .09 * player_height))
    if right - left < 4 or stop - top < 3:
        return False
    hsv = cv2.cvtColor(frame[top:stop, left:right], cv2.COLOR_BGR2HSV)
    hue, sat, val = np.moveaxis(hsv, 2, 0)
    wood = (hue >= 4) & (hue <= 32) & (sat >= 22) & (sat <= 190) & (val >= 110)
    blue_paint = (hue >= 95) & (hue <= 136) & (sat >= 94) & (val >= 70)
    return float((wood | blue_paint).mean()) >= .44


def pose_samples(frames, model, device):
    size = 960
    observations = []
    for start in range(0, len(frames), 4):
        batch = frames[start:start + 4]
        results = model.predict([frame for _, frame in batch], device=device,
                                conf=.27, imgsz=size, verbose=False)
        for (when, frame), predicted in zip(batch, results, strict=True):
            players = []
            if predicted.keypoints is not None:
                boxes = predicted.boxes.xyxy.cpu().tolist()
                joints = predicted.keypoints.data.cpu().tolist()
                for box, pose in zip(boxes, joints, strict=True):
                    if any(pose[index][2] < .24 for index in (5, 6, 11, 12)):
                        continue
                    if not on_playing_surface(frame, box, pose):
                        continue
                    players.append({"time": when, "bbox": box, "joints": pose, "team": torso_team(frame, pose)})
            observations.append({"time": when, "players": players})
    return observations


def persistent_tracks(poses, first_id):
    tracks = []
    for track in stitch_poses(poses):
        if len(track.observations) < 3:
            continue
        colors = Counter(pose["team"] for pose in track.observations if pose["team"])
        team, count = colors.most_common(1)[0] if colors else (None, 0)
        if count < 3 or count < .75 * sum(colors.values()):
            team = None
        tracks.append({
            "track_id": first_id + len(tracks), "team": team, "jersey_number": None,
            "number_source": None, "observations": track.observations,
        })
    return tracks


def nearest(time, records):
    return min(records, key=lambda observed: abs(observed["time"] - time))


def release_track(shooter, tracks, reference):
    from .jersey_tracking import overlap

    if "release_time" not in shooter or "bbox" not in shooter:
        return None
    when = shooter["release_time"]
    samples = [p for p in reference if abs(p["time"] - when) <= .17]
    options = []
    for track in tracks:
        observed = nearest(when, track["observations"])
        if abs(observed["time"] - when) > .085:
            continue
        if shooter.get("team") and track["team"] and shooter["team"] != track["team"]:
            continue
        scores = []
        for sample in samples:
            match = nearest(sample["time"], track["observations"])
            if abs(match["time"] - sample["time"]) <= .062:
                scores.append(overlap(match["bbox"], sample["bbox"]))
        if len(scores) < 3 or overlap(observed["bbox"], shooter["bbox"]) < .40:
            continue
        score = median(scores)
        if score >= .50:
            options.append((score, track))
    options.sort(key=lambda match: match[0], reverse=True)
    if options and (len(options) == 1 or options[0][0] - options[1][0] >= .13):
        return options[0][1]
    return None


def pixel_ball(point, anchors, size):
    x, y, width = rim_at(anchors, point.time, *size)
    return point.time, x + width * point.x, y + width * point.y, point.confidence


def wrist_distances(ball, pose):
    height = pose["bbox"][3] - pose["bbox"][1]
    return sorted(math.hypot(ball[1] - x, ball[2] - y) / height
                  for x, y, confidence in pose["joints"][9:11] if confidence >= .38)


def contact_runs(path, track):
    """Find repeated hand contact after a distinctly free descending approach."""
    observations = track["observations"]
    pose_times = [row["time"] for row in observations]
    candidates = []
    current = []
    for index, ball in enumerate(path):
        near = bisect_left(pose_times, ball[0])
        nearby = observations[max(0, near - 1):near + 1]
        pose = nearest(ball[0], nearby) if nearby else None
        if pose is None or abs(pose["time"] - ball[0]) > .062:
            continue
        distances = wrist_distances(ball, pose)
        if ball[3] < .25 or not distances or distances[0] > .13:
            continue
        if current and ball[0] - current[-1][1][0] > .14:
            candidates.append(current)
            current = []
        current.append((index, ball, pose, distances))
    if current:
        candidates.append(current)
    for run in candidates:
        duration = run[-1][1][0] - run[0][1][0]
        pose_support = len({row[2]["time"] for row in run})
        if duration < .11 or pose_support < 3 or len(run) < 4:
            continue
        first_index, first, pose, _ = run[0]
        player_height = pose["bbox"][3] - pose["bbox"][1]
        approach = []
        for earlier in path[:first_index]:
            if not .06 <= first[0] - earlier[0] <= .37 or earlier[3] < .28:
                continue
            if not .06 <= (first[2] - earlier[2]) / player_height <= .75:
                continue
            if math.hypot(first[1] - earlier[1], first[2] - earlier[2]) / player_height > .90:
                continue
            earlier_pose = nearest(earlier[0], observations)
            pose_gap = abs(earlier[0] - earlier_pose["time"])
            # If the actor only just became visible, compare the incoming
            # ball to their first observed hands. This cannot supply any of
            # the later direct-contact votes required to confirm control.
            visibility_gap = earlier[0] < pose_times[0] and pose_gap <= .12
            if pose_gap > .085 and not visibility_gap:
                continue
            distances = wrist_distances(earlier, earlier_pose)
            if distances and distances[0] >= .16:
                approach.append(earlier)
        if len(approach) >= 2:
            yield run


def catch_ball(shot, next_time, tracks, span, anchors, size):
    """Return the first distinct secure catch supported by one ball path."""
    when = shot["time"]
    options = []
    for index, trajectory in enumerate(ball_tracks(span)):
        if "outgoing_ball_track" in shot and index != shot["outgoing_ball_track"]:
            continue
        points = [p for p in trajectory if when - .12 <= p.time <= min(next_time, when + 2.05)]
        if len(points) < 7:
            continue
        start = points[0]
        if start.time - when > .42 or math.hypot(start.x, start.y) > 1.75:
            continue
        if not any(p.time > when + .22 and p.y > .6 for p in points):
            continue
        path = [pixel_ball(point, anchors, size) for point in points]
        for track in tracks:
            for run in contact_runs(path, track):
                if run[0][1][0] < when + .19:
                    continue
                options.append((run[0][1][0], run[-1][1][0],
                                median(row[3][0] for row in run), track, run, index))
    options.sort(key=lambda entry: (entry[0], entry[2]))
    if not options:
        return None
    first, confirmed, distance, track, run, index = options[0]
    if any(other["track_id"] != track["track_id"] and time - first < .16 and score <= distance + .035
           for time, _, score, other, _, _ in options[1:]):
        return None
    return {
        "kind": "control", "time": round(first, 3), "confirmed_at": round(confirmed, 3),
        "shot_time": when, "track_id": track["track_id"], "team": track["team"], "player": None,
        "bbox": run[0][2]["bbox"], "bbox_time": run[0][2]["time"], "supporting_frames": len(run),
        "possession_evidence": {
            "method": "approaching ball followed by sustained hand contact",
            "ball_track_index": index, "median_hand_distance_player_heights": round(distance, 3),
            "ball_samples": [{"time": ball[0], "x": ball[1], "y": ball[2], "confidence": ball[3]}
                             for _, ball, _, _ in run],
        },
    }


def connect_launch_fragment(shot, diagnostics):
    """Join an early ascending fragment to a rim deflection's observed descent."""
    import numpy as np

    when = shot["time"]
    primary_index = shot["incoming_ball_track"]
    tracks = diagnostics["tracking"]["tracks"]
    primary = tracks[primary_index]
    late = [p for p in primary["points"] if when - 1.5 <= p["time"] < when and p["confidence"] >= .35]
    options = []
    if len(late) >= 6:
        late_dx = late[-1]["x"] - late[0]["x"]
        for index, track in enumerate(tracks):
            if index == primary_index:
                continue
            early = [p for p in track["points"] if when - 1.5 <= p["time"] < late[0]["time"]
                     and p["confidence"] >= .35]
            if len(early) < 5 or late[0]["time"] - early[-1]["time"] > .42:
                continue
            duration = early[-1]["time"] - early[0]["time"]
            early_dx = early[-1]["x"] - early[0]["x"]
            if duration < .16 or early_dx * late_dx <= 0 or early[0]["y"] - early[-1]["y"] < .65:
                continue
            late_speed = abs(late_dx) / (late[-1]["time"] - late[0]["time"])
            if not .55 * late_speed <= abs(early_dx) / duration <= 1.65 * late_speed:
                continue
            points = early + late
            times = np.array([p["time"] - when for p in points])
            x, y = (np.array([p[key] for p in points]) for key in ("x", "y"))
            vx = np.polyfit(times, x, 1)
            vy = np.polyfit(times, y, 2)
            if vy[0] <= 0 or not times[0] < -vy[1] / (2 * vy[0]) < times[-1]:
                continue
            error = np.hypot(np.polyval(vx, times) - x, np.polyval(vy, times) - y)
            typical = float(np.median(error))
            if typical <= .23 and float(max(error)) <= .62:
                options.append((typical, index, early))
    options.sort(key=lambda item: item[0])
    if options and (len(options) == 1 or options[1][0] - options[0][0] >= .09):
        typical, incoming, early = options[0]
        evidence = {"early_track": incoming, "rim_approach_track": primary_index,
                    "median_fit_error_rim_widths": round(typical, 3)}
        return {**primary, "points": early + primary["points"]}, evidence
    return primary, None


def find_release(shot, diagnostics, calibration, ball_model, pose_model, size, capture, fps, device):
    fit_span, joined = diagnostics, None
    if "incoming_ball_track" in shot:
        connected, joined = connect_launch_fragment(shot, diagnostics)
        fit_span = {"tracking": {"tracks": [{**connected, "crossings": [{"time": shot["time"]}]}]}}
    fit = fit_approach(shot, calibration, fit_span)
    if fit is None:
        return {}, None
    when = shot["time"]
    frames = scan_frame_window(capture, fps, max(calibration["start"], when - 1.70), when - .42)
    balls = find_launch_ball(frames, ball_model, shot, calibration, fit)
    poses = pose_observations(pose_model, frames, balls, device) if balls else []
    actor, reason = identify_shooter(balls, poses, calibration, size)
    if actor is not None:
        observations = actor.pop("observations")
        if joined:
            actor["launch_ball_connection"] = joined
        if "feet_time" in actor:
            x, y, width = rim_at(calibration["anchors"], actor["feet_time"], *size)
            actor.update(rim_x=x, rim_y=y, rim_width=width)
        return actor, observations
    return {"unresolved": reason}, None


def shot_actor(shot, pilot_events, pilot_tracks, tracks, span, calibrated, ball_model,
               pose_model, size, capture, fps, device):
    pilot = pilot_events.get((shot["time"], shot.get("original_shot_result", shot["result"])))
    if pilot and "release_time" in pilot:
        release_fields = {
            "release_time", "release_bracket", "bbox", "frame_size", "contact_frames", "team",
            "feet", "feet_time", "foot_keypoints", "feet_bbox", "rim_x", "rim_y", "rim_width",
        }
        candidate = {key: value for key, value in pilot.items() if key in release_fields}
        original = pilot_tracks[pilot["track_id"]]
        candidate_track = release_track(candidate, tracks, original["observations"])
        if candidate_track is not None and not candidate_track["team"]:
            candidate_track["team"] = candidate["team"]
        return candidate, candidate_track, original["observations"], "machine release contact from shooter pass"
    if ball_model is not None:
        candidate, points = find_release(shot, span, calibrated, ball_model, pose_model,
                                         size, capture, fps, device)
        linked = release_track(candidate, tracks, points or [])
        return candidate, linked, points, "machine release contact in possession window"
    return {}, None, None, None


def rebound_event(control, shot):
    if not control or shot["result"] != "missed":
        return None
    shooting_team, controlling_team = shot.get("team"), control["team"]
    result = None
    if shooting_team and controlling_team:
        result = "offensive" if shooting_team == controlling_team else "defensive"
    return {**control, "kind": "rebound",
            "result": result, "shooting_team": shooting_team, "shot_track_id": shot.get("track_id")}


def make_timeline(capture, fps, size, video, diagnostics, spans, pose_model, ball_model,
                  shooters, device, sample_rate):
    shots = detected_shots(diagnostics)
    pilot_events = {(row["time"], row["result"]): row for row in shooters.get("events", [])}
    expected = {(row["time"], row["result"]) for row in diagnostics["events"]}
    if shooters and (shooters.get("source") != "automatic" or shooters.get("video") != video
                     or shooters.get("frame_size") != size or set(pilot_events) != expected):
        raise ValueError("Shooter input must be a raw automatic pass from the same shot export and video.")
    pilot_tracks = {track["track_id"]: track for group in shooters.get("track_sets", [])
                    for track in group["tracks"]}
    if any(track.get("number_anchor") or track.get("number_source") == "manual_anchor"
           for track in pilot_tracks.values()):
        raise ValueError("Do not supply player tracks with reviewed number anchors.")

    track_sets, events, controls, decisions, phases = [], [], [], [], []
    for index, shot in enumerate(shots):
        when, span_index = shot["time"], shot["span"] - 1
        span, calibrated = diagnostics["spans"][span_index], spans[span_index]
        start = max(calibrated["start"], when - 2.2)
        next_time = shots[index + 1]["time"] if index + 1 < len(shots) else math.inf
        stop = min(calibrated["end"], when + 2.65, next_time)
        frames, cut = sample_window(capture, fps, start, stop, sample_rate)
        poses = pose_samples(frames, pose_model, device)
        interval = [frames[0][0], frames[-1][0] + 1 / fps] if frames else None
        del frames
        first_id = 1 + sum(len(group["tracks"]) for group in track_sets)
        tracks = persistent_tracks(poses, first_id)
        shot.update(possession_id=index + 1, team=None, player=None, attempt_points=None)
        control = None
        decision = {"shot_time": when, "possession_id": index + 1, "shot_result": shot["result"]}
        if cut is None or cut > when:
            actor, track, fallback, method = shot_actor(
                shot, pilot_events, pilot_tracks, tracks, span, calibrated, ball_model,
                pose_model, size, capture, fps, device)
            shot.update(actor)
            if fallback and track is None:
                track = {
                    "track_id": max((value["track_id"] for value in tracks), default=first_id - 1) + 1,
                    "team": shot.get("team"), "jersey_number": None, "number_source": None,
                    "observations": fallback,
                }
                tracks.append(track)
            if track is not None:
                actual = nearest(shot["release_time"], track["observations"])
                shot.update(track_id=track["track_id"], bbox=actual["bbox"], bbox_time=actual["time"],
                            team=shot.get("team") or track["team"],
                            possession_evidence={"method": method, "supporting_frames": shot["contact_frames"]})
            elif not shot.get("unresolved"):
                shot["unresolved"] = "no uniquely tracked ball release"

            if shot["result"] in {"unknown", "missed"}:
                control = catch_ball(shot, min(next_time, cut or stop), tracks, span, calibrated["anchors"], size)
        else:
            shot["unresolved"] = "camera cut interrupted the possession window"
        if interval:
            track_sets.append({
                "video": video, "frame_size": size, "interval": interval,
                "track_scope": "stable camera window around an automatic shot", "tracks": tracks,
            })
        if shot.get("track_id") is not None:
            phases.append({"time": shot["release_bracket"][0], "end": shot["release_time"],
                           "kind": "pre_release_control", "possession_id": index + 1,
                           "track_id": shot["track_id"], "team": shot["team"]})
            phases.append({"time": shot["release_time"], "end": when, "kind": "shot_flight",
                           "possession_id": index + 1})
        if control is not None:
            control["possession_id"] = index + 1
            controls.append(control)
            phases.append({"time": control["time"], "end": control["confirmed_at"],
                           "kind": "post_shot_control", "possession_id": index + 1,
                           "track_id": control["track_id"], "team": control["team"]})
        rebound = rebound_event(control, shot)
        events.append(shot)
        if rebound is not None:
            events.append(rebound)
        decision.update(
            release_track_id=shot.get("track_id"), confirmed_control_track_id=control and control["track_id"],
            rebound_status="associated" if rebound else "control only" if control else "unresolved",
        )
        decisions.append(decision)
        print(f"{when:.3f}: {shot['result']} / {shot.get('team')} / {decision['rebound_status']}",
              flush=True)
    return {"source": "automatic", "video": video, "frame_size": size,
            "events": sorted(events, key=lambda event: event["time"]), "track_sets": track_sets,
            "controls": controls, "decisions": decisions, "phases": sorted(phases, key=lambda event: event["time"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("diagnostics", type=Path)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("--shooters", type=Path)
    parser.add_argument("--pose-weights", type=Path, required=True)
    parser.add_argument("--ball-weights", type=Path, help="Optional full-frame release check for unresolved shooters.")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--sample-fps", type=float, default=27.5)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tracks-out", type=Path)
    args = parser.parse_args()
    try:
        import cv2
        from ultralytics import YOLO

        diagnostics = load_json(args.diagnostics)
        spans = read_spans(args.calibration)
        if [(s["start"], s["end"]) for s in spans] != [
                (s["start"], s["end"]) for s in diagnostics["spans"]]:
            raise ValueError("Shot diagnostics must match the supplied calibration spans.")
        if any("tracking" not in span for span in diagnostics["spans"]):
            raise ValueError("Run the shot detector with --trace-tracking to export ball trajectories.")
        if not args.pose_weights.is_file() or not 15 <= args.sample_fps <= 60:
            raise ValueError("Use local pose weights and a sample rate between 15 and 60 Hz.")
        shooters = load_json(args.shooters) if args.shooters else {}
        capture = cv2.VideoCapture(str(args.video))
        try:
            fps = capture.get(cv2.CAP_PROP_FPS)
            size = [int(capture.get(prop)) for prop in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT)]
            if not capture.isOpened() or not math.isfinite(fps) or fps <= 0 or min(size) <= 0:
                raise ValueError("Cannot read the source video.")
            model = YOLO(str(args.pose_weights))
            ball = LocalBasketballDetector(args.ball_weights, args.device) if args.ball_weights else None
            result = make_timeline(capture, fps, size, args.video.name, diagnostics, spans, model, ball,
                                   shooters, args.device, args.sample_fps)
        finally:
            capture.release()
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        if args.tracks_out is not None:
            args.tracks_out.mkdir(parents=True, exist_ok=True)
            for index, group in enumerate(result["track_sets"], 1):
                path = args.tracks_out / f"window-{index:02d}.json"
                path.write_text(json.dumps(group, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
