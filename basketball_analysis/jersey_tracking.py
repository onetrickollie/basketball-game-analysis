"""Track jersey evidence within one continuous, user-selected camera shot.

Pass --court a JSON polygon of normalized court coordinates. Only person boxes
with feet inside that region are tracked. Keep runs within a continuous shot.
--anchors accepts a JSON array of visually verified numbers with time (video
seconds), normalized x/y inside the detected player, team ("Blue" or "White"),
and jersey number as a string. Ambiguous anchors fail instead of guessing.
"""
import argparse
import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .courtvision import DEFAULT_YOLO_WEIGHTS


@dataclass
class Track:
    id: int
    observations: list[dict] = field(default_factory=list)
    team: str | None = None
    jersey_number: str | None = None
    number_anchor: dict | None = None
    crop: np.ndarray | None = None
    crop_height: int = 0


def torso_color(frame, box):
    x1, y1, x2, y2 = box
    width, height = x2 - x1, y2 - y1
    torso = frame[y1 + round(.21 * height):y1 + round(.48 * height),
                  x1 + round(.29 * width):x1 + round(.71 * width)]
    if torso.size == 0:
        return None
    hue, saturation, value = np.moveaxis(cv2.cvtColor(torso, cv2.COLOR_BGR2HSV), 2, 0)
    blue = np.mean((hue >= 95) & (hue <= 138) & (saturation >= 50) & (value >= 37))
    white = np.mean((saturation <= 63) & (value >= 155))
    if blue >= .31 and blue - white >= .13:
        return "Blue"
    if white >= .34 and white - blue >= .13:
        return "White"
    return None


def overlap(first, second):
    ax, ay, bx, by = first
    cx, cy, dx, dy = second
    shared = max(0, min(bx, dx) - max(ax, cx)) * max(0, min(by, dy) - max(ay, cy))
    return shared / ((bx - ax) * (by - ay) + (dx - cx) * (dy - cy) - shared)


def join_tracks(tracks, boxes, teams, sample, when, frame):
    edges = {}
    for track in tracks:
        previous = track.observations[-1]
        if previous["sample"] != sample - 1:
            continue
        for index, (box, team) in enumerate(zip(boxes, teams)):
            if previous["color_observation"] and team and previous["color_observation"] != team:
                continue
            score = overlap(previous["bbox"], box)
            if score >= .20:
                edges[track.id, index] = score
    matches = {}
    for (track_id, index), score in edges.items():
        competing = max((value for (other, candidate), value in edges.items()
                         if (other == track_id) != (candidate == index)), default=0)
        if score - competing >= .12:
            matches[index] = tracks[track_id - 1]
    for index, (box, team) in enumerate(zip(boxes, teams)):
        track = matches.get(index)
        if track is None:
            track = Track(len(tracks) + 1)
            tracks.append(track)
        track.observations.append(dict(time=when, sample=sample, bbox=box, color_observation=team))
        x1, y1, x2, y2 = box
        if y2 - y1 > track.crop_height:
            track.crop_height = y2 - y1
            track.crop = frame[y1:y2, x1:x2].copy()


def apply_anchors(tracks, anchors, width, height, tolerance):
    if not isinstance(anchors, list):
        raise ValueError("Number anchors must be a JSON array.")
    for anchor in anchors:
        if not isinstance(anchor, dict):
            raise ValueError("Every number anchor needs to be an object.")
        when, x, y = (anchor.get(key) for key in ("time", "x", "y"))
        number, team = (anchor.get(key) for key in ("number", "team"))
        if (not all(type(v) in (int, float) and math.isfinite(v) for v in (when, x, y))
                or when < 0 or not 0 < x < 1 or not 0 < y < 1
                or team not in ("Blue", "White")
                or not isinstance(number, str) or not re.fullmatch(r"[0-9]{1,2}", number)):
            raise ValueError(f"Invalid number anchor: {anchor}")
        options = [(abs(obs["time"] - when), track, obs) for track in tracks for obs in track.observations
                   if abs(obs["time"] - when) <= tolerance]
        if options:
            shortest, _, _ = min(options, key=lambda option: option[0])
            options = [(track, obs) for delta, track, obs in options if abs(delta - shortest) < 1e-7
                       and obs["bbox"][0] < x * width < obs["bbox"][2]
                       and obs["bbox"][1] < y * height < obs["bbox"][3]]
        if len(options) != 1:
            raise ValueError(f"Anchor at {when:.3f}s does not select exactly one detected player.")
        track, observation = options[0]
        if track.team != team or observation["color_observation"] not in (None, team):
            raise ValueError(f"Anchor at {when:.3f}s conflicts with the observed jersey color.")
        if track.jersey_number not in (None, number):
            raise ValueError(f"Conflicting jersey numbers supplied for track {track.id}.")
        for other in tracks:
            if (other is not track and other.team == team and other.jersey_number == number
                    and {obs["sample"] for obs in other.observations}.intersection(
                        obs["sample"] for obs in track.observations)):
                raise ValueError(f"Overlapping {team} #{number} anchors on different tracks.")
        track.jersey_number = number
        track.number_anchor = {**anchor, "observed_time": observation["time"]}


def scan(video, model, court, start, end, rate, device):
    capture = cv2.VideoCapture(str(video))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or not math.isfinite(fps) or fps <= 0:
            raise ValueError("Cannot read source video and frame rate.")
        first = math.ceil(start * fps)
        if not capture.set(cv2.CAP_PROP_POS_FRAMES, first):
            raise ValueError("Cannot seek to the first frame.")
        tracks, sample, next_time = [], 0, start
        previous_frame = None
        for index in range(first, math.ceil(end * fps)):
            if not capture.grab():
                raise ValueError("Requested interval extends beyond decodable footage.")
            when = index / fps
            if when + 1e-9 < next_time:
                continue
            while next_time <= when + 1e-9:
                next_time += 1 / rate
            ok, frame = capture.retrieve()
            if not ok:
                raise ValueError("Cannot decode sampled frame.")
            height, width = frame.shape[:2]
            small = cv2.resize(frame, (64, 36)).astype(np.float32)
            if previous_frame is not None and np.mean(abs(small - previous_frame)) > 52:
                raise ValueError(f"Possible camera cut at {when:.3f}s. Use a single camera shot.")
            previous_frame = small
            result = model.predict(frame, classes=[0], conf=.25, imgsz=960,
                                   device=device, verbose=False)[0]
            boxes = []
            for coords in result.boxes.xyxy.cpu().tolist():
                x1, y1, x2, y2 = map(round, coords)
                if (x2 - x1 >= 14 and (y2 - y1) / height >= .07
                        and cv2.pointPolygonTest(court, ((x1 + x2) / (2 * width), y2 / height), False) >= 0):
                    boxes.append((max(0, x1), max(0, y1), min(width, x2), min(height, y2)))
            teams = [torso_color(frame, box) for box in boxes]
            join_tracks(tracks, boxes, teams, sample, round(when, 3), frame)
            sample += 1
        for track in tracks:
            colors = Counter(obs["color_observation"] for obs in track.observations
                             if obs["color_observation"] is not None)
            if colors:
                team, count = colors.most_common(1)[0]
                if count >= 2 and count / sum(colors.values()) >= .8:
                    track.team = team
        return tracks, width, height, sample
    finally:
        capture.release()


def write_tracks(output, tracks, sample_count, video, interval, frame_size):
    output.mkdir()
    records = []
    for track in tracks:
        if len(track.observations) < 2:
            continue
        filename = f"track-{track.id:03d}.jpg"
        if not cv2.imwrite(str(output / filename), track.crop):
            raise OSError(f"Cannot write {filename}.")
        records.append(dict(track_id=track.id, team=track.team, jersey_number=track.jersey_number,
                            number_source="manual_anchor" if track.number_anchor else None,
                            number_anchor=track.number_anchor, review_crop=filename,
                            observations=track.observations))
    report = dict(video=video.name, interval=interval, frame_size=frame_size,
                  coordinates="full-frame pixels, left/top/right/bottom", sample_count=sample_count,
                  track_scope="single camera shot; tracks may fragment", tracks=records)
    (output / "tracks.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--weights", type=Path, default=DEFAULT_YOLO_WEIGHTS)
    parser.add_argument("--start", type=float, required=True)
    parser.add_argument("--end", type=float, required=True)
    parser.add_argument("--court", required=True, help="JSON normalized court polygon")
    parser.add_argument("--anchors", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fps", type=float, default=12)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    try:
        if not (math.isfinite(args.start) and math.isfinite(args.end) and 0 <= args.start < args.end
                and .1 <= args.fps <= 60 and not args.out.exists()):
            raise ValueError("Use valid times, a positive frame rate, and a new output folder.")
        court = np.asarray(json.loads(args.court), dtype=np.float32)
        if (court.ndim != 2 or court.shape[0] < 3 or court.shape[1] != 2
                or not np.isfinite(court).all() or court.min() < 0 or court.max() > 1
                or cv2.contourArea(court) <= 0):
            raise ValueError("Court polygon must contain at least three normalized x/y points with a positive area.")
        if not args.weights.is_file():
            raise ValueError("Local YOLO11n weights are required.")
        from ultralytics import YOLO

        model = YOLO(str(args.weights))
        if model.names.get(0) != "person":
            raise ValueError("The selected model must have person as class 0.")
        tracks, width, height, sample_count = scan(args.video, model, court, args.start, args.end,
                                                   args.fps, args.device)
        if args.anchors:
            apply_anchors(tracks, json.loads(args.anchors.read_text()), width, height, .5 / args.fps + .001)
        write_tracks(args.out, tracks, sample_count, args.video, [args.start, args.end], [width, height])
        print(f"Wrote tracks from {sample_count} frames to {args.out / 'tracks.json'}.")
    except (ValueError, TypeError, OSError, RuntimeError, ImportError, cv2.error) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
