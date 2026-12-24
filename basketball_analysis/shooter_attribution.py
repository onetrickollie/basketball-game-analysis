"""Associate a machine shot with its shooter using launch ball and wrist coordinates."""

import argparse
from dataclasses import dataclass, field
import json
import math
from pathlib import Path

from .courtvision import BALL_LABELS, LocalBasketballDetector, read_spans, rim_at


@dataclass
class PoseTrack:
    observations: list = field(default_factory=list)


def fit_approach(event, span, diagnostics):
    """Fit a smooth camera-stabilized approach to the detector's original track."""
    import numpy as np

    candidates = [track["points"] for track in diagnostics["tracking"]["tracks"]
                  if any(abs(candidate["time"] - event["time"]) < .015
                         for candidate in track["crossings"])]
    if len(candidates) != 1:
        return None
    ball = [p for p in candidates[0]
            if max(span["start"], event["time"] - 1.5) <= p["time"] < event["time"]
            and p["confidence"] >= .15]
    if len(ball) < 6 or ball[-1]["time"] - ball[0]["time"] < .25:
        return None
    times = np.array([p["time"] - event["time"] for p in ball])
    x, y = (np.array([p[axis] for p in ball]) for axis in ("x", "y"))
    weights = np.sqrt([p["confidence"] for p in ball])
    for _ in range(2):
        x_fit = np.polyfit(times, x, 1, w=weights)
        y_fit = np.polyfit(times, y, 2, w=weights)
        error = np.hypot(np.polyval(x_fit, times) - x, np.polyval(y_fit, times) - y)
        weights = weights * np.minimum(1, .28 / np.maximum(error, .01))
    if y_fit[0] <= 0:
        return None
    return x_fit, y_fit


def find_launch_ball(frames, model, event, span, approach):
    """Match raw full-frame balls to the estimated flight path."""
    import numpy as np

    observed = []
    for start in range(0, len(frames), 4):
        batch = frames[start:start + 4]
        images = [frame[:, :, ::-1].copy() for _, frame in batch]
        with model.torch.inference_mode():
            inputs = model.processor(images=images, return_tensors="pt").to(model.device)
            predictions = model.processor.post_process_object_detection(
                model.model(**inputs), threshold=.12, target_sizes=[im.shape[:2] for im in images],
            )
        for (when, frame), predicted in zip(batch, predictions, strict=True):
            height, width = frame.shape[:2]
            x, y, rim_width = rim_at(span["anchors"], when, width, height)
            eta = when - event["time"]
            expected_x = x + np.polyval(approach[0], eta) * rim_width
            expected_y = y + np.polyval(approach[1], eta) * rim_width
            candidates = []
            for box, label, score in zip(predicted["boxes"].cpu().tolist(),
                                         predicted["labels"].cpu().tolist(),
                                         predicted["scores"].cpu().tolist()):
                left, top, right, bottom = box
                if not .08 <= max(right - left, bottom - top) / rim_width <= .80:
                    continue
                px, py = (left + right) / 2, (top + bottom) / 2
                error = math.hypot(px - expected_x, py - expected_y) / rim_width
                if model.labels[label].lower() in BALL_LABELS and error <= .80:
                    candidates.append((error + .10 * (1 - score), px, py, score))
            if candidates:
                _, bx, by, conf = min(candidates)
                observed.append({"time": when, "x": bx, "y": by, "confidence": conf})
    return observed


def torso_team(frame, points):
    """Classify blue and white fabric between the detected shoulders and hips."""
    import cv2
    import numpy as np

    shoulders_hips = [points[i] for i in (5, 6, 12, 11)]
    if any(j[2] < .30 for j in shoulders_hips):
        return None
    polygon = np.array([joint[:2] for joint in shoulders_hips])
    center = polygon.mean(axis=0)
    polygon = (center + .70 * (polygon - center)).astype(np.int32)
    x, y, width, height = cv2.boundingRect(polygon)
    if width < 4 or height < 4 or x < 0 or y < 0 or x + width > frame.shape[1] or y + height > frame.shape[0]:
        return None
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, [polygon - [x, y]], 255)
    hsv = cv2.cvtColor(frame[y:y + height, x:x + width], cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[mask > 0].T
    if len(hue) < 30:
        return None
    blue = ((hue >= 90) & (hue <= 145) & (sat >= 48) & (val >= 42)).mean()
    white = ((sat <= 72) & (val >= 140)).mean()
    if blue >= .26 and blue - white >= .10:
        return "Blue"
    if white >= .41 and white - blue >= .16:
        return "White"
    return None


def pose_observations(pose_model, frames, balls, device):
    """Inspect only the area around the estimated launch."""
    seed = balls[0]
    # A fixed crop through launch keeps the athlete's feet in frame as the ball climbs.
    left = max(0, round(seed["x"] - 350))
    top = max(0, round(seed["y"] - 210))
    right = round(seed["x"] + 350)
    bottom = round(seed["y"] + 420)
    frames = [(when, frame) for when, frame in frames
              if seed["time"] - .16 <= when <= seed["time"] + .63]
    observations = []
    for start in range(0, len(frames), 4):
        batch = frames[start:start + 4]
        images = [frame[top:bottom, left:right].copy() for _, frame in batch]
        predictions = pose_model.predict(images, device=device, conf=.23, imgsz=640, verbose=False)
        for (when, frame), predicted in zip(batch, predictions, strict=True):
            players = []
            if predicted.keypoints is not None:
                boxes = predicted.boxes.xyxy.cpu().tolist()
                joint_sets = predicted.keypoints.data.cpu().tolist()
                for box, joints in zip(boxes, joint_sets, strict=True):
                    box = [value + offset for value, offset in zip(box, (left, top, left, top), strict=True)]
                    joints = [[x + left, y + top, c] for x, y, c in joints]
                    if any(joints[i][2] < .22 for i in (5, 6, 11, 12)):
                        continue
                    team = torso_team(frame, joints)
                    players.append({"time": when, "bbox": box, "joints": joints, "team": team})
            observations.append({"time": when, "players": players})
    return observations


def body_center(pose):
    joints = pose["joints"]
    return tuple(sum(joints[i][axis] for i in (5, 6, 11, 12)) / 4 for axis in range(2))


def pose_height(pose):
    return pose["bbox"][3] - pose["bbox"][1]


def stitch_poses(samples):
    """Keep nearby torso matches across frames without joining conflicting colors."""
    tracks = []
    for row in samples:
        when = row["time"]
        # Overlapping pose detections can describe the same player.
        players = []
        for pose in sorted(row["players"], key=lambda p: sum(j[2] for j in p["joints"]), reverse=True):
            center = body_center(pose)
            if all(math.dist(center, body_center(p)) > .055 * max(pose_height(pose), pose_height(p))
                   for p in players):
                players.append(pose)
        edges = []
        for i, track in enumerate(tracks):
            last = track.observations[-1]
            if when - last["time"] > .10:
                continue
            for j, pose in enumerate(players):
                if last["team"] and pose["team"] and last["team"] != pose["team"]:
                    continue
                scale = max(pose_height(last), pose_height(pose))
                motion = math.dist(body_center(last), body_center(pose)) / scale
                if motion <= .18:
                    edges.append((motion + .25 * abs(pose_height(last) - pose_height(pose)) / scale, i, j))
        used_tracks, used_players = set(), set()
        for _, i, j in sorted(edges):
            if i not in used_tracks and j not in used_players:
                tracks[i].observations.append(players[j])
                used_tracks.add(i)
                used_players.add(j)
        tracks.extend(PoseTrack([pose]) for j, pose in enumerate(players) if j not in used_players)
    return tracks


def wrist_contacts(track, balls):
    """Score consecutive wrist proximity during the start of the incoming arc."""
    by_time = {b["time"]: b for b in balls}
    contact_runs = []
    active = []
    for pose in track.observations:
        ball = by_time.get(pose["time"])
        if not ball or ball["time"] > balls[0]["time"] + .45:
            continue
        j = pose["joints"]
        h = pose_height(pose)
        if h <= 0 or ball["confidence"] < .22:
            continue
        shoulders_y = (j[5][1] + j[6][1]) / 2
        if ball["y"] > shoulders_y + .07 * h:
            continue
        distances = sorted(math.hypot(x - ball["x"], y - ball["y"]) / h
                           for x, y, c in j[9:11] if c >= .33)
        if not distances or distances[0] > .15:
            continue
        if active and ball["time"] - active[-1][0]["time"] > .078:
            contact_runs.append(active)
            active = []
        # Two near wrists add evidence of control, versus a defender's single reach.
        both = .4 if len(distances) == 2 and distances[1] <= .16 else 0.
        score = 1.0 - distances[0] / .20 + both
        active.append((ball, pose, score))
    if active:
        contact_runs.append(active)
    return [run for run in contact_runs if len(run) >= 4 and run[-1][0]["time"] - run[0][0]["time"] >= .055]


def departure(track, run, balls):
    """Bracket release between wrist contact and several upward free-ball frames."""
    by_time = {pose["time"]: pose for pose in track.observations}
    last_ball, _, _ = run[-1]
    free = []
    for ball in balls:
        delta = ball["time"] - last_ball["time"]
        if not 0 < delta <= .19:
            continue
        pose = by_time.get(ball["time"])
        if pose is None:
            continue
        distances = [math.hypot(x - ball["x"], y - ball["y"]) / pose_height(pose)
                     for x, y, c in pose["joints"][9:11] if c >= .33]
        if distances and min(distances) > .17 and ball["y"] < last_ball["y"] - .10 * pose_height(pose):
            free.append(ball)
    if len(free) < 3 or free[0]["time"] - last_ball["time"] > .095:
        return None
    return free[0]


def anchor_feet(track, release_time, span, frame_size):
    """Choose observed pre-jump ankles before the launch's upward movement."""
    width, height = frame_size
    ground = []
    observed = [pose for pose in track.observations if release_time - .29 <= pose["time"] <= release_time - .07]
    for pose in observed:
        ankles = pose["joints"][15:17]
        if any(joint[2] < .65 for joint in ankles):
            continue
        x, y = (sum(joint[axis] for joint in ankles) / 2 for axis in range(2))
        _, rim_y, rim_width = rim_at(span["anchors"], pose["time"], width, height)
        ground.append(((y - rim_y) / rim_width, pose, [round(x, 2), round(y, 2)], ankles))
    if len(ground) < 3:
        return {}
    # Use the lower, consistent foot position rather than feet high during the jump.
    bottom = sorted(item[0] for item in ground)[-3]
    _, pose, feet, ankles = max((item for item in ground if item[0] >= bottom),
                                 key=lambda item: item[1]["time"])
    return {"feet": feet, "feet_time": round(pose["time"], 6),
            "foot_keypoints": ankles, "feet_bbox": pose["bbox"]}


def identify_shooter(balls, poses, span, frame_size):
    """Return a shooter only for a unique contact and release sequence."""
    from collections import Counter

    if len(balls) < 6:
        return None, "too few detected launch ball observations"
    candidates = []
    tracks = stitch_poses(poses)
    for track in tracks:
        for run in wrist_contacts(track, balls):
            free = departure(track, run, balls)
            if free is not None:
                score = sum(row[2] for row in run)
                candidates.append((score, track, run, free))
    candidates.sort(key=lambda result: result[0], reverse=True)
    if not candidates:
        return None, "no sustained wrist contact followed by separation"
    score, track, run, free = candidates[0]
    if any(other is not track and other_score >= .72 * score
           for other_score, other, _, _ in candidates[1:]):
        return None, "multiple player tracks explain the launch"
    last_ball, pose, _ = run[-1]
    when = (last_ball["time"] + free["time"]) / 2
    vote = Counter(p["team"] for p in track.observations if p["team"])
    team, count = vote.most_common(1)[0] if vote else (None, 0)
    if count < 3 or count / sum(vote.values()) < .75:
        team = None
    boxes = [{"time": p["time"], "bbox": p["bbox"], "joints": p["joints"]} for p in track.observations]
    return ({"release_time": round(when, 6), "release_bracket": [last_ball["time"], free["time"]],
             "bbox": pose["bbox"], "frame_size": frame_size, "team": team, "player": None,
             "contact_frames": len(run), "observations": boxes,
             **anchor_feet(track, when, span, frame_size)}, None)


def scan_frame_window(capture, fps, start, end):
    import cv2

    frame_number = math.ceil(start * fps)
    if not capture.set(cv2.CAP_PROP_POS_FRAMES, frame_number):
        return []
    frames = []
    while frame_number / fps <= end:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append((frame_number / fps, frame))
        frame_number += 1
    return frames


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("diagnostics", type=Path, help="Automatic shot detector output with tracking trace.")
    parser.add_argument("calibration", type=Path)
    parser.add_argument("--ball-weights", type=Path, required=True)
    parser.add_argument("--pose-weights", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        import cv2
        from ultralytics import YOLO

        diagnostics = json.loads(args.diagnostics.read_text(encoding="utf-8"))
        spans = read_spans(args.calibration)
        if len(diagnostics["spans"]) != len(spans) or any(
            (d["start"], d["end"]) != (span["start"], span["end"])
            for d, span in zip(diagnostics["spans"], spans)
        ):
            raise ValueError("Shot diagnostics and calibration span boundaries must match.")
        if not args.pose_weights.is_file() or not args.ball_weights.is_dir():
            raise ValueError("Both models need local weights.")
        capture = cv2.VideoCapture(str(args.video))
        if not capture.isOpened():
            raise ValueError("Cannot open video.")
        try:
            fps = capture.get(cv2.CAP_PROP_FPS)
            size = [int(capture.get(prop)) for prop in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT)]
            if not math.isfinite(fps) or fps <= 0 or min(size) <= 0:
                raise ValueError("Video frame rate or frame size is unavailable.")
            model = LocalBasketballDetector(args.ball_weights, args.device)
            pose_model = YOLO(str(args.pose_weights))
            output = {"source": "automatic", "video": args.video.name,
                      "frame_size": size, "events": [], "track_sets": []}
            for event in diagnostics["events"]:
                when = event["time"]
                span_index = event["span"] - 1
                span = spans[span_index]
                span_diag = diagnostics["spans"][span_index]
                fit = fit_approach(event, span, span_diag)
                result = {"time": when, "kind": "shot", "result": event["result"],
                          "team": None, "player": None, "attempt_points": None}
                actor, blocker = None, "missing fitted incoming ball arc"
                if fit is not None:
                    frames = scan_frame_window(capture, fps, max(span["start"], when - 1.70), when - .42)
                    balls = find_launch_ball(frames, model, event, span, fit)
                    poses = pose_observations(pose_model, frames, balls, args.device) if balls else []
                    actor, blocker = identify_shooter(balls, poses, span, size)
                if actor:
                    observations = actor.pop("observations")
                    track_id = len(output["track_sets"]) + 1
                    output["track_sets"].append({"video": args.video.name, "frame_size": size,
                        "interval": [observations[0]["time"], observations[-1]["time"] + 1 / fps],
                        "tracks": [{"track_id": track_id, "team": actor["team"], "jersey_number": None,
                                    "number_source": None, "observations": observations}]})
                    result.update(actor, track_id=track_id)
                    if "feet_time" in actor:
                        rim = rim_at(span["anchors"], actor["feet_time"], *size)
                        result.update(rim_x=rim[0], rim_y=rim[1], rim_width=rim[2])
                else:
                    result["unresolved"] = blocker
                output["events"].append(result)
                print(when, result.get("release_time"), result["team"], blocker or "associated", flush=True)
        finally:
            capture.release()
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.exit(1, str(exc) + "\n")


if __name__ == "__main__":
    main()
