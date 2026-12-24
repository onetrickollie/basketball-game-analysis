"""Local shot review for calibrated basketball video intervals."""
import argparse
import bisect
import csv
import html
import json
import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.parse import quote

from .player_attribution import link_player_events
from .player_stats import player_stat_lines
from .tracking_review import write_tracking_review


MIN_TRACK_POINTS = 4
BALL_LABELS = {"ball", "basketball", "sports ball"}
DEFAULT_YOLO_WEIGHTS = Path(__file__).resolve().parents[1] / "assets/models/yolo11n.pt"
CONFLICTING_OUTCOMES = "Ball tracks gave conflicting results for the same shot."


@dataclass(frozen=True)
class Point:
    time: float
    x: float
    y: float
    confidence: float


@dataclass(frozen=True)
class Shot:
    time: float
    result: str
    reason: str
    span: int
    trace: list[Point]


def classify(track, span, crossings=None):
    """Coordinates are measured in rim widths, with positive y downwards."""
    for before, after in zip(track, track[1:]):
        if before.y > 0 or after.y <= 0 or after.y <= before.y:
            continue
        gap = after.time - before.time
        fraction = -before.y / (after.y - before.y)
        cross_x = before.x + (after.x - before.x) * fraction
        when = before.time + gap * fraction
        if crossings is not None:
            crossing = {"time": when, "x": cross_x, "gap_seconds": gap}
            crossings.append(crossing)
        if abs(cross_x) > 1.25:
            if crossings is not None:
                crossing["decision"] = "outside_rim_window"
            continue
        prior = [p for p in track if before.time - 0.65 <= p.time <= before.time]
        if not any(p.y < -0.30 for p in prior):
            if crossings is not None:
                crossing["decision"] = "no_prior_point_above_rim"
            continue
        velocity = (after.y - before.y) / gap
        if velocity < 0.45:
            if crossings is not None:
                crossing["decision"] = "descent_too_slow"
            continue
        following = [p for p in track if when < p.time <= when + 0.30]
        below = any(p.y > 0.23 and abs(p.x) < 0.52 for p in following)
        away = any(p.y > 0.28 and abs(p.x) > 0.72 for p in following)
        if gap > 0.16:
            result, reason = "unknown", "The ball track was interrupted near the rim."
        elif abs(cross_x) < 0.34 and below:
            result, reason = "made", "The ball descended near the center of the rim and continued below it."
        elif abs(cross_x) > 0.61 and away and not below:
            result, reason = "missed", "The ball descended beside the rim and stayed outside."
        else:
            result, reason = "unknown", "The ball was detected near the rim, but the outcome was unclear."
        if crossings is not None:
            crossing.update(decision="candidate", result=result, reason=reason)
        trace = [p for p in track if when - 0.65 <= p.time <= when + 0.30]
        yield Shot(round(when, 3), result, reason, span, trace)


def arc_contacts(track):
    """Yield observed or bracketable rim approaches after an airborne arc."""
    for index in range(3, len(track)):
        arrival = track[index]
        # Allow the approach to stop on the near side of the rim.
        if abs(arrival.x) > 1.65 or not -1.55 <= arrival.y <= 0.85:
            continue
        recent = [point for point in track[:index] if arrival.time - point.time <= 1.4]
        if len(recent) < 3:
            continue
        apex_index = min(range(len(recent)), key=lambda i: recent[i].y)
        apex = recent[apex_index]
        lead = recent[:apex_index]
        if not lead or apex.y > -1.30 or arrival.y - apex.y < 0.60:
            continue
        start = max(lead, key=lambda point: point.y)
        if start.y - apex.y < 0.40 or abs(start.x - arrival.x) < 2.0:
            continue
        descent = arrival.time - apex.time
        if descent < 0.12 or (arrival.y - apex.y) / descent < 1.4:
            continue
        if math.hypot(arrival.x, arrival.y) <= 0.68:
            yield arrival.time, arrival, index, False
            continue
        previous = recent[-1]
        dt = arrival.time - previous.time
        vx = (arrival.x - previous.x) / dt
        vy = (arrival.y - previous.y) / dt
        toward = -(arrival.x * vx + arrival.y * vy)
        if toward <= 0 or vy <= 1.0:
            continue
        delay = toward / (vx * vx + vy * vy)
        if delay <= 0.22 and math.hypot(arrival.x + vx * delay, arrival.y + vy * delay) <= 0.65:
            yield arrival.time + delay, arrival, index, True


def observed_net_transit(arrival, after, corridor):
    """Keep observations linking the ball at the rim to a descent in the net."""
    if abs(arrival.x) > 0.65 or not -0.60 <= arrival.y <= 0.25:
        return []
    transit = []
    previous = arrival
    for point in after:
        # The ball can rattle above the ring. A departure from the rim area,
        # or a gap near the rim, breaks the evidence for a through-net path.
        if point.time - previous.time > 0.16 or abs(point.x) > 0.65 or point.y < -0.60:
            return []
        transit.append(point)
        if point.time == corridor[-1].time:
            return transit
        previous = point
    return []


def split_net_transit(track, index, projected_time, nearby_tracks):
    """Recover a projected approach only when one fragment shows the rim crossing."""
    previous, arrival = track[index - 1:index + 1]
    matches = []
    for fragment in nearby_tracks:
        if fragment is track or len(fragment) < 3:
            continue
        start = fragment[0]
        if abs(start.time - projected_time) > 0.12 or math.hypot(start.x, start.y) > 0.68:
            continue
        for i, (above, below) in enumerate(zip(fragment, fragment[1:])):
            gap = above.time - arrival.time
            if not 0 < gap <= 0.16 or not -0.60 <= above.y < 0 < below.y <= 0.35:
                continue
            if max(abs(above.x), abs(below.x)) > 0.30 or below.time - above.time > 0.10:
                continue
            # Use the same motion tolerance as the frame-to-frame ball association.
            scale = min(gap / (arrival.time - previous.time), 2.5)
            x = arrival.x + scale * (arrival.x - previous.x)
            y = arrival.y + scale * (arrival.y - previous.y)
            if (math.hypot(above.x - x, above.y - y) > 0.75 + 5 * gap
                    or math.hypot(above.x - arrival.x, above.y - arrival.y) > 0.55 + 18 * gap):
                continue
            when = above.time - above.y / (below.y - above.y) * (below.time - above.time)
            if abs(when - projected_time) > 0.10:
                continue
            # Verify a centered descent before considering any later lateral exit.
            descent = [above, below]
            for point in fragment[i + 2:]:
                last = descent[-1]
                if point.time - last.time > 0.10 or abs(point.x) > 0.30 or point.y < last.y:
                    break
                descent.append(point)
                if point.y >= 0.35:
                    matches.append((when, descent))
                    break
            if descent[-1].y >= 0.35 and len(descent) > 2:
                break
    return matches[0] if len(matches) == 1 else None


def classify_approach(track, nearby_tracks, span, crossings):
    """For a basketball detector, separate an incoming arc from a rebound."""
    contacts = list(arc_contacts(track))
    # A direct observation takes priority over extrapolating the final approach.
    contacts.sort(key=lambda contact: (contact[3], contact[0]))
    for when, arrival, index, projected in contacts:
        outside = []
        inside = []
        interrupted_transit = False
        for nearby in nearby_tracks:
            after = [point for point in nearby if when < point.time <= when + 0.64]
            if len(after) < 2:
                continue
            start = after[0]
            if start.time - when > 0.48 or math.hypot(start.x, start.y) > 1.30:
                continue
            drop = [point for point in after if 0.25 <= point.y <= 1.6]
            corridor = [point for point in drop if abs(point.x) <= 0.30]
            if start.time - when <= 0.22 and len(corridor) >= 2 and len(corridor) == len(drop):
                if corridor[-1].y - corridor[0].y >= 0.30:
                    transit = observed_net_transit(arrival, after, corridor)
                    if transit:
                        inside.append(transit)
                    else:
                        interrupted_transit = True
            # Both an escape beside the net and a bounce back out of the rim
            # count as outcome evidence when they are observed across frames.
            side = [point for point in drop if abs(point.x) > 0.30]
            if len(side) >= 2 and not corridor and side[-1].y - side[0].y >= 0.30:
                outside.append(after)
            if start.time - when <= 0.25:
                for point in after[1:]:
                    away = abs(point.x) >= 1.05 and abs(point.x) - abs(start.x) >= 0.55 and point.y < 0.60
                    if away and point.confidence >= 0.25 and math.hypot(point.x - start.x, point.y - start.y) >= 0.65:
                        outside.append(after)
                        break
        if projected and not (inside or outside):
            split = split_net_transit(track, index, when, nearby_tracks)
            if split is None:
                continue
            when, follow = split
            result, reason = "made", "Observed a centered rim crossing and descent in a linked near-rim ball track."
        elif outside and not inside:
            result, reason, follow = "missed", "Observed shot arc and the ball moving away beside the rim.", outside[0]
        elif inside and not outside:
            result, reason, follow = "made", "Observed shot arc and a centered descent through the net.", inside[0]
        elif interrupted_transit and not inside:
            result, reason, follow = "unknown", "Observed shot arc reached the rim, but the descent track broke near the net.", []
        else:
            result, reason, follow = "unknown", "Observed shot arc reached the rim. The outcome was unclear.", []
        trace = sorted(set([point for point in track[:index + 1] if point.time >= when - 0.80] + follow),
                       key=lambda point: point.time)
        if crossings is not None:
            crossings.append({"time": when, "x": arrival.x, "decision": "candidate",
                              "result": result, "projected_contact": projected, "reason": reason})
        return [Shot(round(when, 3), result, span=span, reason=reason, trace=trace)]
    return []


class Tracks:
    def __init__(self, trace=False, require_approach=False):
        self.active = []
        self.finished = []
        self.samples = [] if trace else None
        self.expired_fragments = [] if trace else None
        self.track_records = [] if trace else None
        self.require_approach = require_approach

    def update(self, when, points):
        if self.samples is not None:
            self.samples.append((when, points))
        fresh = []
        for track in self.active:
            if when - track[-1].time <= 0.25:
                fresh.append(track)
            elif len(track) >= MIN_TRACK_POINTS:
                self.finished.append(track)
            elif self.expired_fragments is not None:
                self.expired_fragments.append(track)
        self.active = fresh
        edges = []
        for i, track in enumerate(self.active):
            last = track[-1]
            dt = when - last.time
            x, y = last.x, last.y
            if len(track) > 1:
                prev = track[-2]
                scale = min(dt / (last.time - prev.time), 2.5)
                x += scale * (last.x - prev.x)
                y += scale * (last.y - prev.y)
            for j, point in enumerate(points):
                error = math.hypot(point.x - x, point.y - y)
                displacement = math.hypot(point.x - last.x, point.y - last.y)
                if error <= 0.75 + 5 * dt and displacement <= 0.55 + 18 * dt:
                    edges.append((error + 0.18 * (1 - point.confidence), i, j))
        used_tracks, used_points = set(), set()
        for _, i, j in sorted(edges):
            if i not in used_tracks and j not in used_points:
                self.active[i].append(points[j])
                used_tracks.add(i)
                used_points.add(j)
        self.active.extend([p] for j, p in enumerate(points) if j not in used_points)

    def shots(self, span):
        events = []
        nearby_tracks = self.finished + self.active
        if self.track_records is not None:
            self.track_records.clear()
        for index, track in enumerate(nearby_tracks):
            if self.track_records is None:
                if len(track) >= MIN_TRACK_POINTS:
                    events.extend(self.classify_track(track, nearby_tracks, span))
                continue
            ended = "expired" if index < len(self.finished) else "span_end"
            events.extend(self.trace_track(track, span, ended, nearby_tracks))
        if self.expired_fragments is not None:
            for track in self.expired_fragments:
                self.trace_track(track, span, "expired", nearby_tracks)
        events.sort(key=lambda shot: shot.time)
        merged = []
        for event in events:
            if not merged or event.time - merged[-1].time > 0.60:
                merged.append(event)
                continue
            previous = merged[-1]
            if {previous.result, event.result} == {"made", "missed"}:
                merged[-1] = Shot(previous.time, "unknown", CONFLICTING_OUTCOMES, span, previous.trace)
            elif previous.result == "unknown" and previous.reason != CONFLICTING_OUTCOMES:
                merged[-1] = event if event.result != "unknown" else previous
        return merged

    def classify_track(self, track, nearby_tracks, span, crossings=None):
        if self.require_approach:
            return classify_approach(track, nearby_tracks, span, crossings)
        return list(classify(track, span, crossings))

    def trace_track(self, track, span, ended, nearby_tracks):
        crossings = []
        short = len(track) < MIN_TRACK_POINTS
        shots = [] if short else self.classify_track(track, nearby_tracks, span, crossings)
        if short:
            decision = "too_few_points"
        elif shots:
            decision = "candidate"
        elif crossings:
            decision = "crossing_rejected"
        else:
            decision = "no_descending_rim_crossing"
        self.track_records.append({
            "ended": ended, "decision": decision,
            "points": [asdict(point) for point in track], "crossings": crossings,
        })
        return shots

    def tracking_trace(self):
        return {
            "coordinates": "rim widths from rim center, positive y down",
            "minimum_track_points": MIN_TRACK_POINTS,
            "samples": [{"time": when, "detections": [asdict(point) for point in points]}
                        for when, points in self.samples],
            "tracks": sorted(self.track_records, key=lambda track: track["points"][0]["time"]),
        }


def read_spans(path):
    spans = json.loads(path.read_text(encoding="utf-8"))["spans"]
    stop = -1
    for span in spans:
        start, end = span["start"], span["end"]
        keys = span["anchors"]
        if not math.isfinite(start) or not math.isfinite(end) or not 0 <= start < end or start < stop or not keys:
            raise ValueError("Enter nonempty spans in chronological order with no overlap and at least one rim anchor per span.")
        previous = -1
        for key in keys:
            t, x, y, w = (key[k] for k in ("time", "x", "y", "width"))
            if not all(math.isfinite(v) for v in (t, x, y, w)):
                raise ValueError("A rim anchor contains an invalid number.")
            if not start <= t <= end or t <= previous or not 0 < x < 1 or not 0 < y < 1 or not 0 < w < 0.5:
                raise ValueError("Rim anchors must be within their span and in chronological order, with normalized coordinates and width.")
            previous = t
        stop = end
    if not spans:
        raise ValueError("Export at least one span with a rim anchor.")
    return spans


def rim_at(keys, when, width, height):
    right = bisect.bisect_right(keys, when, key=lambda key: key["time"])
    a = keys[max(0, right - 1)]
    b = keys[min(len(keys) - 1, right)]
    fraction = (when - a["time"]) / (b["time"] - a["time"]) if a is not b else 0
    x, y, w = (a[k] + fraction * (b[k] - a[k]) for k in ("x", "y", "width"))
    return x * width, y * height, w * width


def ball_points(model, ball_class, frame, when, rim, args):
    _, _, w = rim
    points = detect_ball_points(model, ball_class, frame, when, rim, args,
                                max(90, 9 * w), max(110, 11 * w), max(45, 4 * w))
    if getattr(args, "near_rim_pass", False) and not any(near_rim(point) for point in points):
        # Keep wider context in the primary pass. This crop gives a small ball
        # more input pixels when the primary pass found nothing near the basket.
        close_points = detect_ball_points(model, ball_class, frame, when, rim, args,
                                          max(2, 5 * w), max(2, 6.5 * w), max(2, 3.5 * w))
        points.extend(point for point in close_points if near_rim(point))
    return points


def near_rim(point):
    return abs(point.x) <= 3.5 and -3 <= point.y <= 2.75


def detect_ball_points(model, ball_class, frame, when, rim, args, horizontal, above, below):
    x, y, w = rim
    height, width = frame.shape[:2]
    left, right = max(0, int(x - horizontal)), min(width, int(x + horizontal))
    top = max(0, int(y - above))
    bottom = min(height, int(y + below))
    result = model.predict(
        frame[top:bottom, left:right], classes=[ball_class], conf=args.conf,
        imgsz=args.imgsz, device=args.device, max_det=12, verbose=False,
    )[0]
    points = []
    for box, score in zip(result.boxes.xyxy.cpu().tolist(), result.boxes.conf.cpu().tolist()):
        x1, y1, x2, y2 = box
        if 0.04 <= max(x2 - x1, y2 - y1) / w <= 0.9:
            points.append(Point(when, (left + (x1 + x2) / 2 - x) / w,
                                (top + (y1 + y2) / 2 - y) / w, score))
    return points


def rfdetr_ball_points(model, frame, when, rim, confidence):
    detections = model.predict(frame[:, :, ::-1].copy(), threshold=confidence)
    boxes = zip(detections.xyxy, detections.data["class_name"], detections.confidence)
    return filter_rim_boxes(boxes, when, rim)


def filter_rim_boxes(boxes, when, rim):
    x, y, w = rim
    horizontal, above, below = max(90, 9 * w), max(110, 11 * w), max(45, 4 * w)
    points = []
    for box, label, score in sorted(boxes, key=lambda item: item[2], reverse=True):
        if label.lower() not in BALL_LABELS:
            continue
        x1, y1, x2, y2 = map(float, box)
        dx, dy = (x1 + x2) / 2 - x, (y1 + y2) / 2 - y
        if abs(dx) <= horizontal and -above <= dy <= below and 0.04 <= max(x2 - x1, y2 - y1) / w <= 0.9:
            point = Point(when, dx / w, dy / w, float(score))
            if all(math.hypot(point.x - other.x, point.y - other.y) > 0.22 for other in points):
                points.append(point)
    return points


class LocalBasketballDetector:
    """Full-frame inference with the exported Transformers RF-DETR model."""

    def __init__(self, weights, device):
        import torch
        from transformers import AutoImageProcessor, AutoModelForObjectDetection

        self.torch = torch
        self.device = torch.device(device or "cpu")
        self.processor = AutoImageProcessor.from_pretrained(weights, local_files_only=True)
        self.model = AutoModelForObjectDetection.from_pretrained(weights, local_files_only=True).eval().to(self.device)
        self.labels = self.model.config.id2label
        if not any(label.lower() in BALL_LABELS for label in self.labels.values()):
            raise ValueError("Local basketball checkpoint must contain a ball class.")

    def ball_points(self, frame, when, rim, confidence, zoom=False):
        left, top = 0, 0
        if zoom:
            x, y, width = rim
            radius = 13 * width
            height, frame_width = frame.shape[:2]
            left, right = max(0, round(x - radius)), min(frame_width, round(x + radius))
            top, bottom = max(0, round(y - 0.50 * radius)), min(height, round(y + 0.62 * radius))
            frame = frame[top:bottom, left:right]
        rgb = frame[:, :, ::-1].copy()
        with self.torch.inference_mode():
            inputs = self.processor(images=rgb, return_tensors="pt").to(self.device)
            output = self.model(**inputs)
            detections = self.processor.post_process_object_detection(
                output, threshold=confidence, target_sizes=[rgb.shape[:2]],
            )[0]
        boxes = zip(detections["boxes"].cpu().tolist(),
                    (self.labels[label] for label in detections["labels"].cpu().tolist()),
                    detections["scores"].cpu().tolist())
        points = filter_rim_boxes(boxes, when, (rim[0] - left, rim[1] - top, rim[2]))
        if zoom:
            return [point for point in points if abs(point.x) <= 1.4 and -1.3 <= point.y <= 1.7]
        return points


def resolve_rim_outcomes(events, tracks, capture, model, span, fps, confidence):
    """Rescan only unresolved shot outcomes at higher spatial scale."""
    import cv2

    review = []
    updated = []
    for event in events:
        if event.result != "unknown":
            updated.append(event)
            continue
        # The unresolved event trace contains the end of its original approach.
        arrival = event.trace[-1] if event.trace else None
        incoming = next((track for track in tracks.finished + tracks.active if arrival in track), None)
        if not incoming:
            updated.append(event)
            continue
        first = math.ceil(max(span["start"], event.time) * fps)
        end = min(span["end"], event.time + 0.64)
        if not capture.set(cv2.CAP_PROP_POS_FRAMES, first):
            updated.append(event)
            continue
        close = Tracks(trace=tracks.samples is not None)
        frame_number = first
        next_sample = first / fps
        while frame_number / fps <= end:
            ok, frame = capture.read()
            when = frame_number / fps
            frame_number += 1
            if not ok:
                break
            if when + 1e-9 < next_sample:
                continue
            while next_sample <= when + 1e-9:
                next_sample += 1 / 60
            height, width = frame.shape[:2]
            rim = rim_at(span["anchors"], when, width, height)
            close.update(when, model.ball_points(frame, when, rim, confidence, zoom=True))
        # Reuse the frozen arc and decision rule. A conflicting or incomplete
        # zoom trajectory remains unknown, and cannot create additional events.
        candidate = classify_approach(incoming, close.finished + close.active, event.span, None)
        if candidate and candidate[0].time == event.time and candidate[0].result != "unknown":
            shot = candidate[0]
            event = Shot(shot.time, shot.result, shot.reason + " Confirmed in a zoomed rim pass.", shot.span, shot.trace)
        updated.append(event)
        record = {"time": event.time, "result": event.result}
        if close.samples is not None:
            record["samples"] = [{"time": when, "detections": [asdict(point) for point in points]}
                                 for when, points in close.samples]
        review.append(record)
    return updated, review


def scan(video, spans, args):
    import cv2

    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise ValueError("Could not open the video.")
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("Could not read the video frame rate. Convert it to a constant-frame-rate MP4.")
        backend = getattr(args, "ball_backend", "yolo")
        if backend == "basketball-v2":
            model = LocalBasketballDetector(args.weights, args.device)
        elif backend == "rfdetr":
            from rfdetr import RFDETRNano

            model = RFDETRNano(pretrain_weights=args.weights, device=args.device or "cpu")
            if not any(label.lower() in BALL_LABELS for label in model.class_names):
                raise ValueError("RF-DETR checkpoint must contain a ball class.")
        else:
            from ultralytics import YOLO

            model = YOLO(args.weights)
            ball_class = next((i for i, name in model.names.items()
                               if name.lower() in BALL_LABELS), None)
            if ball_class is None:
                raise ValueError("The model must contain a sports ball, basketball, or ball class.")
        events, diagnostics = [], []
        trace_tracking = getattr(args, "trace_tracking", False)
        for number, span in enumerate(spans, start=1):
            first = math.ceil(span["start"] * fps)
            capture.set(cv2.CAP_PROP_POS_FRAMES, first)
            tracks = Tracks(trace=trace_tracking, require_approach=backend == "basketball-v2")
            samples = frames_with_ball = 0
            frame_number = first
            next_sample = span["start"]
            print(f"Analyzing interval {number}/{len(spans)} ({span['start']:.1f}–{span['end']:.1f}s)", flush=True)
            while frame_number / fps < span["end"]:
                ok, frame = capture.read()
                if not ok:
                    raise ValueError("The span extends past the last decodable frame. Shorten the final span.")
                when = frame_number / fps
                frame_number += 1
                if when + 1e-9 < next_sample:
                    continue
                while next_sample <= when + 1e-9:
                    next_sample += 1 / args.sample_fps
                height, width = frame.shape[:2]
                rim = rim_at(span["anchors"], when, width, height)
                if backend == "basketball-v2":
                    points = model.ball_points(frame, when, rim, args.conf)
                elif backend == "rfdetr":
                    points = rfdetr_ball_points(model, frame, when, rim, args.conf)
                else:
                    points = ball_points(model, ball_class, frame, when, rim, args)
                frames_with_ball += bool(points)
                tracks.update(when, points)
                samples += 1
            found = tracks.shots(number)
            rim_reviews = []
            if backend == "basketball-v2" and getattr(args, "rim_outcome_pass", False):
                found, rim_reviews = resolve_rim_outcomes(found, tracks, capture, model, span, fps, args.conf)
            events.extend(found)
            diagnostics.append({
                "start": span["start"], "end": span["end"], "anchors": len(span["anchors"]),
                "frames": samples, "ball_frames": frames_with_ball, "candidates": len(found),
            })
            if trace_tracking:
                diagnostics[-1]["tracking"] = tracks.tracking_trace()
                diagnostics[-1]["rim_anchors"] = span["anchors"]
            if getattr(args, "near_rim_pass", False):
                diagnostics[-1]["near_rim_pass"] = True
            if backend != "yolo":
                diagnostics[-1]["ball_backend"] = backend
            if rim_reviews:
                diagnostics[-1]["rim_outcome_pass"] = rim_reviews
        return events, diagnostics
    finally:
        capture.release()


def write_report(video, output, events, diagnostics, player_stats=None, player_evidence=(),
                 tracking_spans=None, review_directory=None):
    clip_dir = output / "clips"
    clip_dir.mkdir()
    rows = []
    for index, event in enumerate(events, start=1):
        clip = f"clips/{index:04d}.mp4"
        start = max(0, event.time - 4)
        subprocess.run(
            ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-ss", f"{start:.3f}",
             "-i", str(video), "-t", "8", "-map", "0:v:0", "-an", "-c:v", "libx264",
             "-preset", "fast", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
             "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output / clip)],
            check=True,
        )
        rows.append({"time": event.time, "result": event.result, "span": event.span,
                     "reason": event.reason, "clip": clip})
    fields = ["time", "result", "span", "reason", "clip"]
    with (output / "events.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    saved_events = [asdict(event) for event in events]
    (output / "diagnostics.json").write_text(json.dumps({
        "spans": diagnostics, "events": saved_events,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    if tracking_spans is not None:
        write_tracking_review(video, output, tracking_spans, diagnostics, saved_events, rim_at)
    write_review(video, output, rows, diagnostics, player_stats, player_evidence,
                 review_directory=review_directory)


def player_stats_html(teams, sampled=False):
    groups = []
    for color, players in (teams or {}).items():
        heading = html.escape(color)
        if players:
            rows = "".join(
                f'<tr><th scope="row">#{number}</th><td>{line["points"]}</td>'
                f'<td>{line["rebounds"]}</td><td>{line["assists"]}</td></tr>'
                for number, line in sorted(players.items(), key=lambda item: (int(item[0]), item[0]))
            )
            body = (
                '<table><thead><tr><th scope="col">Jersey</th><th scope="col">Points</th>'
                '<th scope="col">Rebounds</th><th scope="col">Assists</th></tr></thead>'
                f'<tbody>{rows}</tbody></table>'
            )
        else:
            body = "<p>Player stats pending.</p>"
        groups.append(f'<div class="team" data-color="{html.escape(color.lower(), quote=True)}">'
                      f'<h3>{heading} team</h3>{body}</div>')
    if any((teams or {}).values()):
        description = ("Totals for the sampled possessions below." if sampled
                       else "Totals from supplied player events.")
    else:
        description = "Points, rebounds, and assists will appear when player events are available."
    return (f'<section class="box-score" lang="en" aria-labelledby="player-stats">'
            f'<h2 id="player-stats">Player stats</h2><p>{description}</p>'
            f'<div class="teams">{"".join(groups)}</div></section>')


def player_evidence_html(video, evidence):
    if not evidence:
        return ""
    source = video.resolve().as_uri()
    include_model = any("model_number" in row for row in evidence)
    model_header = "<th>Automatic jersey read</th>" if include_model else ""
    rows = []
    for row in evidence:
        when = row["time"]
        minutes, seconds = divmod(when, 60)
        href = html.escape(f"{source}#t={max(0, when - 1):.3f}", quote=True)
        kind = {"shot": "Shot", "control": "Possession gained", "pass": "Pass", "dead_ball": "Dead ball"}[row["kind"]]
        if row.get("rebound"):
            kind = f'{row["rebound"].capitalize()} rebound'
        if row["kind"] == "shot" and type(row.get("attempt_points")) is int and row["attempt_points"] in (2, 3):
            kind = f'{row["attempt_points"]}-point attempt'
        if row["result"]:
            kind += f' · {row["result"]}'
        number = row.get("model_number")
        model_cell = f'<td>{html.escape("#" + number if number else "No confident read")}</td>' if include_model else ""
        rows.append(
            f'<tr><td><a href="{href}">{int(minutes)}:{seconds:04.1f}</a></td>'
            f'<td>{html.escape(kind)}</td><td>{html.escape(row["jersey"] or "Unresolved")}</td>'
            f'{model_cell}<td>{html.escape(row["evidence"])}</td></tr>'
        )
    return f"""<div class="event-evidence" lang="en">
<h2>Linked player events</h2>
<p>Sampled events and actor locations were annotated from the video. Verified jerseys contribute to the player totals above. Automatic jersey reads measure number recognition only.</p>
<div class="table-scroll" tabindex="0" aria-label="Linked player events table">
<table><thead><tr><th>Video time</th><th>Event</th><th>Jersey</th>{model_header}<th>Evidence</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table></div></div>"""


def write_review(video, output, rows, diagnostics, player_stats=None, player_evidence=(),
                 *, review_directory=None):
    labels = {"made": "Made", "missed": "Missed", "unknown": "Needs review"}
    cards = []
    for row in rows:
        cards.append(f'<article data-result="{row["result"]}"><h2>{row["time"]:.2f}s · {labels[row["result"]]}</h2>'
                     f'<video src="{row["clip"]}" controls preload="none"></video>'
                     f'<p>{html.escape(row["reason"])}</p></article>')
    summaries = "".join(
        f'<tr><td>{s["start"]:.1f}–{s["end"]:.1f}s</td><td>{s["anchors"]}</td>'
        f'<td>{s["ball_frames"]}/{s["frames"]}</td><td>{s["candidates"]}</td></tr>'
        for s in diagnostics
    )
    counts = " · ".join(f'{label} {sum(row["result"] == result for row in rows)}'
                        for result, label in labels.items())
    tracking_link = (' · <a href="tracking-review.html">Rim and ball tracking review</a>'
                     if (output / "tracking-review.html").is_file() else "")
    video_path = video.resolve()
    try:
        relative_video = os.path.relpath(video_path, (review_directory or output).resolve())
        source = quote(Path(relative_video).as_posix())
    except ValueError:
        source = video_path.as_uri()
    source_player = f"""<div class="source" lang="en">
<h2>Source video</h2><video src="{source}" controls playsinline preload="none"></video>
<p><a href="{source}">Open the source video</a></p></div>"""
    findings_path = output / "review-findings.txt"
    findings = ""
    if findings_path.is_file():
        items = "".join(f"<li>{html.escape(line.strip())}</li>"
                        for line in findings_path.read_text(encoding="utf-8").splitlines()
                        if line.strip())
        if items:
            findings = f'<aside class="findings" lang="en"><h2>Latest findings</h2><ul>{items}</ul></aside>'
    if rows:
        summary = "<p>Timestamps show the estimated rim-height crossing, measured from the start of the video.</p>"
        playback = f"""<p><label>Filter <select id="filter"><option value="">All outcomes</option>
<option value="made">Made</option><option value="missed">Missed</option><option value="unknown">Needs review</option>
</select></label></p><section class="shot-clips">{''.join(cards)}</section>
<script>document.querySelector('#filter').onchange = e => document.querySelectorAll('article').forEach(
 card => {{card.hidden = !!e.target.value && card.dataset.result !== e.target.value; if (card.hidden) card.querySelector('video').pause();}});
</script>"""
    else:
        total_time = sum(span["end"] - span["start"] for span in diagnostics)
        total_frames = sum(span["frames"] for span in diagnostics)
        ball_frames = sum(span["ball_frames"] for span in diagnostics)
        summary = f"""<aside class="empty" lang="en">
<h2>0 automatically detected shot candidates</h2>
<p>The detector analyzed {total_time:.1f} seconds across {len(diagnostics)} intervals.
It accepted a ball detection in {ball_frames:,} of {total_frames:,} sampled frames.
There are no candidate replay clips for this run.</p></aside>"""
        playback = ""
    content = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Shot review</title><style>
body{{margin:2rem auto;padding:0 1rem;max-width:1050px;font:16px/1.45 system-ui;background:#121720;color:#edf1f8}}
.shot-clips{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,270px),1fr));gap:1rem;margin-top:1rem}}
article{{background:#1d2634;border-radius:12px;padding:1rem;min-width:0}}
table{{width:100%;border-collapse:collapse;background:#1d2634;font-variant-numeric:tabular-nums}}
caption{{padding:.65rem .85rem;text-align:left;font-weight:600;background:#1d2634}}
td,th{{text-align:left;vertical-align:top;padding:.55rem .85rem;border-top:1px solid #354356}}
thead th{{background:#273345;border-color:#48576b;font-size:.875rem}}
tbody tr:nth-child(even){{background:#222d3d}}
td small,th small{{display:block;margin-top:.15rem;color:#becada;font-weight:400}}
.table-scroll{{overflow-x:auto;margin:.75rem 0 1.25rem;border:1px solid #354356;border-radius:8px}}
.table-scroll:focus-visible,summary:focus-visible{{outline:2px solid #a8d6ff;outline-offset:2px}}
.table-scroll table{{min-width:29rem}}
.table-scroll .method-detail{{min-width:45rem}}
.time-cell,.count-cell{{white-space:nowrap}}
.count-cell{{text-align:right}}
details{{margin:1rem 0}}
summary{{cursor:pointer;font-weight:600;width:fit-content}}
video{{width:100%;background:#080a0e}} h2{{font-size:1rem}} a{{color:#a8d6ff}} select{{font:inherit}}
aside.empty,aside.findings{{background:#1d2634;border-left:3px solid #a8d6ff;padding:.75rem 1rem;border-radius:6px}}
aside.empty h2,aside.findings h2{{font-size:1.25rem;margin:0}} aside.empty p{{margin:.45rem 0 0}}
aside.findings li{{margin:.4rem 0}}
.source{{max-width:780px;margin-top:1.5rem}}
.box-score{{display:block;margin:1.5rem 0}}
.box-score h2{{font-size:1.25rem;margin:0}}
.teams{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,340px),1fr));gap:1rem}}
.team{{border:1px solid #48576b;border-radius:10px;padding:1rem;min-width:0;overflow-x:auto}}
.team[data-color="blue"]{{border-top:3px solid #78aaff}}
.team[data-color="white"]{{border-top:3px solid #eef1f8}}
.team h3{{margin:0 0 .6rem;font-size:1rem}} .team p{{margin:0}}
.team table{{width:100%;padding:0;font-variant-numeric:tabular-nums}}
.event-evidence{{margin:1.5rem 0}}
.event-evidence h2{{font-size:1.25rem}}
</style><h1>Shot review</h1><p>{html.escape(video.name)} · {counts}</p>
{summary}<p><a href="events.csv">Events CSV</a> ·
<a href="diagnostics.json">Ball track diagnostics</a>{tracking_link}</p>
{findings}
{source_player}
{player_stats_html(player_stats, sampled=bool(player_evidence))}
{player_evidence_html(video, player_evidence)}
<div class="event-evidence" lang="en">
<h2>Automatic shot detection diagnostics</h2>
<p>Rim anchors are reference positions used to follow the hoop. Ball detections count sampled frames with at least one accepted ball box. Shot candidates count events inferred from ball tracks.</p>
<div class="table-scroll" tabindex="0" aria-label="Shot detection diagnostics table">
<table><thead><tr><th>Video interval</th><th>Rim anchors</th><th>Ball detections / frames sampled</th><th>Shot candidates</th></tr></thead>
<tbody>{summaries}</tbody></table></div></div>{playback}</html>"""
    (output / "review.html").write_text(content, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--spans", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--refresh-review", action="store_true",
                        help="Regenerate an existing review page from its event CSV and diagnostics.")
    parser.add_argument("--player-events", type=Path, help="JSON array of player-attributed game events.")
    parser.add_argument("--player-tracks", action="append", default=[], metavar="NAME=PATH",
                        help="A jersey track file used to resolve actor anchors in player events.")
    parser.add_argument("--jersey-color", action="append", default=[], help="A team color to show in the report.")
    parser.add_argument("--weights", default=str(DEFAULT_YOLO_WEIGHTS))
    parser.add_argument("--ball-backend", choices=("yolo", "rfdetr", "basketball-v2"), default="yolo",
                        help="Ball detector. basketball-v2 expects a local Transformers model directory.")
    parser.add_argument("--device", default=None, help="cpu, mps, or GPU index")
    parser.add_argument("--sample-fps", type=float, default=15)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.15)
    parser.add_argument("--trace-tracking", action="store_true",
                        help="Include sampled ball detections, tracks and shot decisions in diagnostics.json.")
    parser.add_argument("--tracking-review", action="store_true",
                        help="Build a silent rim/ball overlay review. Implies --trace-tracking on a new run.")
    parser.add_argument("--near-rim-pass", action="store_true",
                        help="Retry at higher image scale when the primary pass finds no ball near the rim.")
    parser.add_argument("--rim-outcome-pass", action="store_true",
                        help="With basketball-v2, confirm unresolved outcomes with a short zoomed scan.")
    args = parser.parse_args()
    if args.tracking_review:
        if args.spans is None or not shutil.which("ffmpeg"):
            parser.error("--tracking-review requires the run's --spans file and ffmpeg.")
        args.trace_tracking = True
    if not args.refresh_review and args.ball_backend == "rfdetr":
        if not Path(args.weights).is_file() or args.near_rim_pass:
            parser.error("RF-DETR requires local weights and does not use --near-rim-pass.")
    if not args.refresh_review and args.ball_backend == "basketball-v2":
        if not Path(args.weights).is_dir() or args.near_rim_pass:
            parser.error("basketball-v2 requires a local model directory and does not use --near-rim-pass.")
    if not args.refresh_review and args.rim_outcome_pass and args.ball_backend != "basketball-v2":
        parser.error("--rim-outcome-pass requires --ball-backend basketball-v2.")
    if not args.video.is_file():
        parser.error("The video file could not be found.")
    if not args.refresh_review and (
        args.spans is None or args.out.exists() or not shutil.which("ffmpeg")
        or not 4 <= args.sample_fps <= 120 or not 0 < args.conf <= 1 or args.imgsz < 32
    ):
        parser.error("Check the video, FFmpeg, and analysis options. Choose a new output directory.")
    try:
        player_events = json.loads(args.player_events.read_text(encoding="utf-8-sig")) if args.player_events else []
        track_windows = {}
        for spec in args.player_tracks:
            name, separator, track_path = spec.partition("=")
            if not separator or not name or not track_path or name in track_windows:
                raise ValueError("--player-tracks needs a unique NAME=PATH.")
            window = json.loads(Path(track_path).read_text(encoding="utf-8"))
            if window.get("video") != args.video.name:
                raise ValueError(f"Track set {name!r} belongs to a different video.")
            track_windows[name] = window
        player_events, evidence = link_player_events(player_events, track_windows)
        stats = player_stat_lines(player_events, args.jersey_color)
        if args.refresh_review:
            with (args.out / "events.csv").open(encoding="utf-8", newline="") as file:
                rows = [{**row, "time": float(row["time"])} for row in csv.DictReader(file)]
            saved = json.loads((args.out / "diagnostics.json").read_text(encoding="utf-8"))
            diagnostics = saved["spans"]
            if args.tracking_review:
                write_tracking_review(args.video.resolve(), args.out, read_spans(args.spans),
                                      diagnostics, saved["events"], rim_at)
            write_review(args.video, args.out, rows, diagnostics, stats, evidence)
            print(f"Updated {args.out / 'review.html'}")
            return
        spans = read_spans(args.spans)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        events, diagnostics = scan(args.video.resolve(), spans, args)
        with TemporaryDirectory(prefix=".courtvision-", dir=args.out.parent) as temp:
            staged = Path(temp) / "report"
            staged.mkdir()
            write_report(args.video.resolve(), staged, events, diagnostics, stats, evidence,
                         tracking_spans=spans if args.tracking_review else None,
                         review_directory=args.out)
            staged.rename(args.out)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, ImportError, subprocess.SubprocessError) as exc:
        sys.exit(f"Analysis failed: {exc}")
    print(f"Generated {len(events)} shot candidates. Open {args.out / 'review.html'}.")


if __name__ == "__main__":
    main()
