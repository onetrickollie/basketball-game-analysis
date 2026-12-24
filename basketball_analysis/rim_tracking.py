"""Track a manually seeded rim forward through one continuous camera shot."""

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path

import cv2

from .courtvision import read_spans


@dataclass(frozen=True)
class TrackResult:
    """A contiguous set of accepted anchors and the reason tracking stopped."""

    anchors: list[dict[str, float]]
    stop_reason: str
    rejected_at: float | None = None


def templates_for(gray, x, y, width):
    """Use the rim and nearby backboard to preserve context when the net moves."""
    height, frame_width = gray.shape
    left = max(0, math.floor(x - 1.75 * width))
    right = min(frame_width, math.ceil(x + 1.75 * width))
    top = max(0, math.floor(y - 2.4 * width))
    bottom = min(height, math.ceil(y + 0.45 * width))
    patch = gray[top:bottom, left:right]
    if min(patch.shape) < 8 or patch.std() < 5:
        raise ValueError("The seed region is too small or flat to track.")
    templates = []
    for scale in (0.68, 0.76, 0.84, 0.92, 1.0, 1.08, 1.16, 1.25, 1.36, 1.48):
        resized = cv2.resize(patch, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
        sx = resized.shape[1] / patch.shape[1]
        sy = resized.shape[0] / patch.shape[0]
        templates.append((resized, (x - left) * sx, (y - top) * sy, width * sx))
    return templates


def locate(gray, templates, previous, motion_limit):
    """Search only near the previous accepted rim position."""
    x, y, width = previous
    margin = max(12, motion_limit * width)
    height, frame_width = gray.shape
    left = max(0, math.floor(x - margin - max(dx for _, dx, _, _ in templates)))
    top = max(0, math.floor(y - margin - max(dy for _, _, dy, _ in templates)))
    right = min(frame_width, math.ceil(x + margin + max(t.shape[1] - dx for t, dx, _, _ in templates)))
    bottom = min(height, math.ceil(y + margin + max(t.shape[0] - dy for t, _, dy, _ in templates)))
    region = gray[top:bottom, left:right]
    best = (float("-inf"), x, y, width)
    for template, dx, dy, size in templates:
        if not 0.76 * width <= size <= 1.32 * width:
            continue
        th, tw = template.shape
        if region.shape[0] < th or region.shape[1] < tw:
            continue
        matches = cv2.matchTemplate(region, template, cv2.TM_CCOEFF_NORMED)
        rx = max(0, math.ceil(x - margin - left - dx))
        ry = max(0, math.ceil(y - margin - top - dy))
        ex = max(0, math.floor(x + margin - left - dx) + 1)
        ey = max(0, math.floor(y + margin - top - dy) + 1)
        local = matches[ry:ey, rx:ex]
        if local.size:
            _, score, _, (mx, my) = cv2.minMaxLoc(local)
            if score > best[0]:
                best = score, left + rx + mx + dx, top + ry + my + dy, size
    return best


def track_rim(video, seed, end, sample_fps=5.0, min_score=0.62):
    """Return anchors from a normalized seed until end or the first weak match.

    Time follows the detector's frame-index clock. Use constant-frame-rate
    footage and provide a fresh seed after a camera cut or tracking loss.
    """
    if not math.isfinite(sample_fps) or sample_fps <= 0:
        raise ValueError("Sample rate must be positive and finite.")
    if not math.isfinite(min_score) or not 0 < min_score <= 1:
        raise ValueError("Minimum match score must be in (0, 1].")
    if not math.isfinite(end) or end <= seed["time"]:
        raise ValueError("End time must be after the seed.")

    capture = cv2.VideoCapture(str(video))
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or not math.isfinite(fps) or fps <= 0:
            raise ValueError("Unable to open video or read its frame rate.")
        seed_index = round(seed["time"] * fps)
        if not capture.set(cv2.CAP_PROP_POS_FRAMES, seed_index):
            raise ValueError("Unable to seek to the seed frame.")
        ok, frame = capture.read()
        if not ok:
            raise ValueError("Unable to decode the seed frame.")

        height, width = frame.shape[:2]
        previous = seed["x"] * width, seed["y"] * height, seed["width"] * width
        templates = templates_for(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), *previous)
        anchors = [dict(seed)]
        period = 1 / min(sample_fps, fps)
        next_sample = max(seed["time"], seed_index / fps) + period
        index = seed_index + 1
        while index / fps <= end:
            when = index / fps
            index += 1
            if not capture.grab():
                return TrackResult(anchors, "video ended before the requested time", when)
            if when + 1e-9 < next_sample:
                continue
            next_sample += period
            ok, frame = capture.retrieve()
            if not ok:
                return TrackResult(anchors, "unable to decode sampled frame", when)
            motion_limit = max(1.0, 10 * (when - anchors[-1]["time"]))
            score, x, y, rim_width = locate(
                cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), templates, previous, motion_limit
            )
            if score < min_score or not (0 < x < width and 0 < y < height and rim_width < width / 2):
                return TrackResult(anchors, f"weak or missing match ({max(0, score):.2f})", when)
            anchors.append(dict(time=when, x=x / width, y=y / height, width=rim_width / width))
            previous = x, y, rim_width
        return TrackResult(anchors, "requested end reached")
    finally:
        capture.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--seed-from", required=True, type=Path, help="Existing spans JSON")
    parser.add_argument("--span", type=int, default=1, help="One-based seed interval index")
    parser.add_argument("--anchor", type=int, default=1, help="One-based seed anchor index")
    parser.add_argument("--end", type=float, help="Last time to track, in video seconds")
    parser.add_argument("--sample-fps", type=float, default=5.0)
    parser.add_argument("--min-score", type=float, default=0.62)
    parser.add_argument("--out", required=True, type=Path, help="New spans JSON file")
    args = parser.parse_args()
    try:
        spans = read_spans(args.seed_from)
        if not 1 <= args.span <= len(spans):
            raise ValueError("Seed interval index is out of range.")
        span = spans[args.span - 1]
        if not 1 <= args.anchor <= len(span["anchors"]):
            raise ValueError("Seed anchor index is out of range.")
        seed = span["anchors"][args.anchor - 1]
        end = args.end if args.end is not None else span["end"]
        tracked = track_rim(args.video, seed, end, args.sample_fps, args.min_score)
        print(f"{len(tracked.anchors)} accepted anchors; {tracked.stop_reason}.")
        if tracked.rejected_at is not None:
            print(f"Tracking rejected at {tracked.rejected_at:.3f}s. Re-seed after that point.")
        if len(tracked.anchors) < 2:
            raise ValueError("No tracked interval to export.")
        result = {"spans": [{"start": seed["time"], "end": tracked.anchors[-1]["time"],
                             "anchors": tracked.anchors}]}
        with args.out.open("x", encoding="utf-8") as file:
            file.write(json.dumps(result, indent=2) + "\n")
    except (OSError, ValueError, KeyError, TypeError, cv2.error) as exc:
        parser.exit(1, f"Rim tracking failed: {exc}\n")


if __name__ == "__main__":
    main()
