"""Estimate three-point range from automatic shooter feet and painted court lines."""

import argparse
import itertools
import json
import math
from pathlib import Path

import cv2
import numpy as np


# NCAA men's painted lane and central part of the arc, in feet. This geometry
# does not cover the corner straightaways or courts with another line layout.
LANE = np.float32([[0, -6], [19, -6], [19, 6], [0, 6]])
RIM_CENTER = 5.25
ARC_RADIUS = 22 + 1.75 / 12
ARC_ANGLES = np.linspace(-1.12, 1.12, 91)
FOOT_MARGIN = 0.65


def project(points, transform):
    return cv2.perspectiveTransform(np.float32(points).reshape(1, -1, 2), transform)[0]


def arc(angles, radius=ARC_RADIUS):
    return np.column_stack((RIM_CENTER + radius * np.cos(angles), radius * np.sin(angles)))


def line_segment(segment):
    a, b = np.reshape(segment, (2, 2))
    if a[0] > b[0]:
        a, b = b, a
    dx, dy = b - a
    line = np.cross(np.r_[a, 1.0], np.r_[b, 1.0])
    length = math.hypot(dx, dy)
    return line / length, math.degrees(math.atan2(dy, dx)), length


def intersection(a, b):
    x, y, z = np.cross(a, b)
    if abs(z) < 1e-6:
        return float("nan"), float("nan")
    return x / z, y / z


def ridge_at(signal, points):
    x, y = np.rint(points).astype(int).T
    height, width = signal.shape
    good = (x >= 2) & (x < width - 2) & (y >= 2) & (y < height - 2)
    x, y = x[good], y[good]
    return np.max([signal[y + j, x + i] for i, j in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))], axis=0)


def court_features(frame, rim):
    """Find candidate lines on the edge of the saturated blue key."""
    rx, ry, rw = rim
    hue, saturation, value = cv2.split(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV))
    paint = ((hue >= 94) & (hue <= 128) & (saturation > 100) & (value > 50)).astype(np.uint8)
    closed = cv2.morphologyEx(paint * 255, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    edges = cv2.Canny(closed, 50, 150)
    h, w = paint.shape
    region = np.zeros_like(edges)
    region[max(0, int(ry + 1.8 * rw)):min(h, int(ry + 10 * rw)),
           max(0, int(rx - 12 * rw)):min(w, int(rx + 12 * rw))] = 1
    raw = cv2.HoughLinesP(edges * region, 1, np.pi / 180, 18, minLineLength=19, maxLineGap=9)
    segments = [line_segment(s) for s in raw.reshape(-1, 4)] if raw is not None else []
    length_edges = [line for line, angle, length in segments if abs(angle) < 16 and length >= 1.7 * rw]
    width_edges = [line for line, angle, length in segments if 28 < abs(angle) < 78 and length >= 0.9 * rw]

    # White stripes locally raise luma and lower saturation compared with wood.
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    saturation = saturation.astype(np.float32)
    signal = (gray - cv2.GaussianBlur(gray, (0, 0), 3.8)
              + 0.35 * (cv2.GaussianBlur(saturation, (0, 0), 3.8) - saturation))
    return paint, signal, length_edges, width_edges


def lane_hypotheses(paint, signal, length_edges, width_edges, rim):
    rx, ry, rw = rim
    results = []

    def y_at_rim(line):
        a, b, c = line
        return -(a * rx + c) / b

    for first, second in itertools.combinations(length_edges, 2):
        top, bottom = sorted((first, second), key=y_at_rim)
        ty, by = y_at_rim(top), y_at_rim(bottom)
        if not 2.3 < (by - ty) / rw < 5.8 or not 2.8 < (ty - ry) / rw < 7:
            continue

        def x_at_middle(line):
            a, b, c = line
            return -(b * (ty + by) / 2 + c) / a

        for first, second in itertools.combinations(width_edges, 2):
            left, right = sorted((first, second), key=x_at_middle)
            lx, rr = x_at_middle(left), x_at_middle(right)
            if not lx + 0.2 * rw < rx < rr - 0.2 * rw or not 7.2 < (rr - lx) / rw < 14.6:
                continue
            baseline, foul_line = (right, left) if (rr - rx) < (rx - lx) else (left, right)
            corners = np.float32([intersection(top, baseline), intersection(top, foul_line),
                                  intersection(bottom, foul_line), intersection(bottom, baseline)])
            if not np.isfinite(corners).all() or np.abs(corners).max() > 1500:
                continue
            if not cv2.isContourConvex(corners):
                continue
            transform = cv2.getPerspectiveTransform(LANE, corners)
            region = np.zeros_like(paint)
            cv2.fillConvexPoly(region, np.rint(corners).astype(int), 1)
            stained = paint[region != 0]
            if not stained.size or stained.mean() < 0.48:
                continue
            visible = ridge_at(signal, project(arc(ARC_ANGLES), transform))
            if visible.size < 35:
                continue
            aligned = float((visible > 8).mean())
            if aligned < 0.30:
                continue
            score = aligned + 0.4 * float(stained.mean())
            results.append((score, aligned, transform, corners))
    return sorted(results, key=lambda row: row[0], reverse=True)


def local_arc_fit(signal, floor_to_image, foot_angles):
    """Refine the nominal arc against nearby unobstructed stripe pixels."""
    if np.max(np.abs(foot_angles)) > 1.16:
        return None
    angles = np.linspace(max(-1.20, foot_angles.mean() - 0.50),
                         min(1.20, foot_angles.mean() + 0.48), 121)
    # Remove the immediate shooter area so shoes or shorts cannot supply
    # evidence for the stripe itself.
    angles = angles[(angles < foot_angles.min() - 0.13) | (angles > foot_angles.max() + 0.13)]
    fits = []
    for offset in np.arange(-2.4, 2.41, 0.15):
        points = project(arc(angles, ARC_RADIUS + offset), floor_to_image)
        # Skip bottom-of-frame crowd/graphics, and leave a margin above them.
        values = ridge_at(signal, points[points[:, 1] < signal.shape[0] * 0.83])
        if values.size >= 20:
            hits = float((values > 7).mean())
            strength = float(np.clip(values, 0, 18).mean())
            fits.append((strength, hits, float(offset)))
    if not fits:
        return None
    strength, hits, offset = max(fits)
    if hits < 0.42 or strength < 6 or abs(offset) > 2.25:
        return None
    # Competing peaks more than half a foot away must not be similarly strong.
    radii = [radius for score, share, radius in fits
             if score >= strength - 0.60 and share >= 0.42 and abs(radius) <= 2.25]
    return offset, min(radii), max(radii), hits


def estimate_range(frame, feet, rim):
    height, width = frame.shape[:2]
    scale = 768 / width
    frame = cv2.resize(frame, (768, round(height * scale)), interpolation=cv2.INTER_AREA)
    feet = np.asarray(feet, dtype=float) * scale
    rim = np.asarray(rim, dtype=float) * scale
    paint, signal, lengths, widths = court_features(frame, rim)
    hypotheses = lane_hypotheses(paint, signal, lengths, widths, rim)
    result = {"attempt_points": None, "range_reason": "court geometry unresolved"}
    if not hypotheses or hypotheses[0][1] < 0.37:
        return result, frame
    estimates = []
    for score, global_support, transform, corners in hypotheses[:8]:
        if score < hypotheses[0][0] - 0.075:
            break
        floor_feet = project(feet, np.linalg.inv(transform))
        dx, dy = (floor_feet - [RIM_CENTER, 0]).T
        fit = local_arc_fit(signal, transform, np.arctan2(dy, dx))
        if fit:
            offset, low, high, local_support = fit
            radii = np.hypot(dx, dy)
            estimates.append((radii - ARC_RADIUS - high, radii - ARC_RADIUS - low,
                              offset, transform, corners, global_support, local_support))
    if len(estimates) < 2:
        result["range_reason"] = "insufficient support for the visible arc near the shooter"
        return result, frame
    low = np.min([row[0] for row in estimates], axis=0)
    high = np.max([row[1] for row in estimates], axis=0)
    if np.min(low) > FOOT_MARGIN:
        result.update(attempt_points=3, range_reason="both feet clearly outside the fitted central arc")
    elif np.max(high) < -FOOT_MARGIN:
        result.update(attempt_points=2, range_reason="both feet clearly inside the fitted central arc")
    else:
        result["range_reason"] = "one or both feet too close to the arc for a reliable decision"
    offset, transform, corners, global_support, local_support = estimates[0][2:]
    result.update(foot_clearance_feet=np.round(np.column_stack((low, high)), 2).tolist(),
                  competing_court_fits=len(estimates), arc_support=round(global_support, 3),
                  nearby_arc_support=round(local_support, 3), lane_corners=(corners / scale).round(1).tolist())
    cv2.polylines(frame, [np.rint(corners).astype(np.int32)], True, (0, 220, 255), 1, cv2.LINE_AA)
    edge = project(arc(ARC_ANGLES, ARC_RADIUS + offset), transform)
    cv2.polylines(frame, [np.rint(edge).astype(np.int32)], False, (0, 215, 0), 2, cv2.LINE_AA)
    for foot in feet:
        cv2.circle(frame, tuple(np.rint(foot).astype(int)), 4, (30, 30, 255), -1, cv2.LINE_AA)
    return result, frame


def grounded_samples(windows, event, feet, rim_width):
    when = event["feet_time"]
    for window in windows:
        if not window["interval"][0] <= when <= window["interval"][1]:
            continue
        for track in window["tracks"]:
            if track["track_id"] != event.get("track_id"):
                continue
            for row in track["observations"]:
                offset = abs(row["time"] - when)
                if not 0.002 < offset <= 0.045:
                    continue
                nearby = np.asarray(row["joints"][15:17], dtype=float)
                if (nearby.shape == (2, 3) and np.isfinite(nearby).all()
                        and min(nearby[:, 2]) >= 0.65
                        and np.max(np.linalg.norm(nearby[:, :2] - feet[:, :2], axis=1)) <= 0.18 * rim_width):
                    yield row["time"], nearby[:, :2]


def score_video(video_path, data, evidence_path=None):
    if data.get("source") != "automatic" or data.get("video") != video_path.name:
        raise ValueError("Expected automatic shooter events for the source video")
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise OSError(f"Cannot read {video_path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    events = []
    try:
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("Cannot determine the source frame rate")
        for source in data["events"]:
            if source.get("kind") != "shot":
                continue
            event = {key: source.get(key) for key in ("kind", "time", "result", "team", "player", "track_id")}
            event.update(attempt_points=None, range_reason="automatic pre-release foot position unavailable")
            when, release = source.get("feet_time"), source.get("release_time")
            feet = np.asarray(source.get("foot_keypoints", []), dtype=float)
            rim = [source.get(key) for key in ("rim_x", "rim_y", "rim_width")]
            if (isinstance(when, (float, int)) and isinstance(release, (float, int))
                    and 0.05 <= release - when <= 0.45 and feet.shape == (2, 3)
                    and np.isfinite(feet).all() and min(feet[:, 2]) >= 0.65
                    and all(isinstance(v, (float, int)) and math.isfinite(v) for v in rim) and rim[2] > 0):
                capture.set(cv2.CAP_PROP_POS_FRAMES, round(when * fps))
                read, image = capture.read()
                if read and list(image.shape[1::-1]) == source.get("frame_size"):
                    info, overlay = estimate_range(image, feet[:, :2], rim)
                    samples = []
                    for nearby_time, nearby_feet in grounded_samples(data.get("track_sets", []), source, feet, rim[2]):
                        capture.set(cv2.CAP_PROP_POS_FRAMES, round(nearby_time * fps))
                        read, frame = capture.read()
                        if read:
                            nearby, _ = estimate_range(frame, nearby_feet, rim)
                            samples.append({"time": round(nearby_time, 6), "attempt_points": nearby["attempt_points"]})
                    agreement = [sample["attempt_points"] for sample in samples if sample["attempt_points"] is not None]
                    if info["attempt_points"] is not None and (
                        len(agreement) < 2 or any(points != info["attempt_points"] for points in agreement)
                    ):
                        info.update(attempt_points=None, range_reason="nearby grounded samples did not confirm the range")
                    info["nearby_grounded_frames"] = samples
                    event.update(info, feet_time=when, foot_keypoints=feet.tolist())
                    if evidence_path is not None:
                        label = f"{event['attempt_points']} pt" if event["attempt_points"] else "Unresolved"
                        cv2.putText(overlay, label, (16, overlay.shape[0] - 22),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
                        cv2.imwrite(str(evidence_path / f"range-{event['time']:.3f}.jpg"), overlay)
            events.append(event)
    finally:
        capture.release()
    return {"source": "automatic", "video": video_path.name,
            "method": "painted-key homography and visible-arc fit at inferred takeoff", "events": events}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("shooter_events", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--evidence-dir", type=Path)
    args = parser.parse_args()
    if args.evidence_dir is not None:
        args.evidence_dir.mkdir(parents=True, exist_ok=True)
    results = score_video(args.video, json.loads(args.shooter_events.read_text()), args.evidence_dir)
    args.out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
