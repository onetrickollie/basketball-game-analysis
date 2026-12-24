"""Detect rims in sampled video frames without calibration or a saved camera view."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

from .courtvision import read_spans, rim_at

RAW_THRESHOLD = 0.10


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def predict_video(video, weights, labels, device, sample_fps, batch_size, view, start=0):
    import cv2
    from rfdetr import RFDETRNano

    cap = cv2.VideoCapture(str(video))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or not math.isfinite(fps) or fps <= 0 or count <= 0:
            raise ValueError("Video must have a usable frame count and frame rate.")
        required = {row["frame"] for row in labels}
        if any(not 0 <= index < count for index in required):
            raise ValueError("A labeled frame lies outside the video.")
        stride = max(1, round(fps / sample_fps)) if sample_fps else count
        first = math.ceil(start * fps)
        grid_start = math.ceil(first / stride) * stride
        selected = required | (set(range(grid_start, count, stride)) if sample_fps else set())
        if not selected:
            raise ValueError("No frames selected. Supply labels or a positive sample rate.")
        model = RFDETRNano(pretrain_weights=str(weights), num_classes=5, device=device)
        classes = model.class_names
        names = classes.values() if isinstance(classes, dict) else classes
        if "rim" not in names:
            raise ValueError(f"Local model has no rim class: {classes}")
        predictions, images, batch = [], [], []
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        for index in range(max(selected) + 1):
            if not cap.grab():
                raise ValueError(f"Video could not be decoded at frame {index}.")
            if index not in selected:
                continue
            ok, bgr = cap.retrieve()
            if not ok:
                raise ValueError(f"Video frame {index} could not be retrieved.")
            # This inference view is independent of reference labels. The upper
            # crop reduces the extent of the scene being resized into the model.
            if view == "upper":
                bgr = bgr[:round(height * 0.70)]
            images.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            batch.append(index)
            if len(batch) == batch_size or index == max(selected):
                results = model.predict(images, threshold=RAW_THRESHOLD, include_source_image=False)
                if not isinstance(results, list):
                    results = [results]
                for frame, result in zip(batch, results, strict=True):
                    rims = []
                    for box, score, name in zip(
                        result.xyxy, result.confidence, result.data["class_name"], strict=True
                    ):
                        if name == "rim":
                            rims.append({"xyxy": [float(v) for v in box], "score": float(score)})
                    predictions.append({"frame": frame, "time": frame / fps, "rims": rims})
                if len(predictions) % 50 < len(batch):
                    print(f"Detected rims on {len(predictions)} / {len(selected)} sampled frames", flush=True)
                batch, images = [], []
        return {
            "video": str(video), "weights": str(weights), "fps": fps,
            "width": width, "height": height, "frame_count": count,
            "device": device, "sample_fps": sample_fps, "stride_frames": stride,
            "raw_threshold": RAW_THRESHOLD, "view": view, "predictions": predictions,
        }
    finally:
        cap.release()


def scene_cuts(video, start, end, fps):
    """Locate pronounced adjacent-frame image changes to break interpolation."""
    import cv2

    cap = cv2.VideoCapture(str(video))
    try:
        first = max(0, math.floor(start * fps))
        if not cap.isOpened() or not cap.set(cv2.CAP_PROP_POS_FRAMES, first):
            raise ValueError("Unable to open the source video at the requested time.")
        previous = None
        cuts = []
        for index in range(first, math.floor(end * fps) + 1):
            success, frame = cap.read()
            if not success:
                raise ValueError(f"Unable to decode the source video at frame {index}.")
            thumbnail = cv2.resize(frame, (80, 45), interpolation=cv2.INTER_AREA)
            if previous is not None:
                error = sum(cv2.mean(cv2.absdiff(previous, thumbnail))[:3]) / (3 * 255)
                if error >= 0.18:
                    cuts.append(index / fps)
            previous = thumbnail
        return cuts
    finally:
        cap.release()


def export_spans(raw, cuts, threshold, start):
    """Select one rim per continuous stretch using only video predictions."""
    from bisect import bisect_right

    if not raw["sample_fps"]:
        raise ValueError("Export requires predictions on a regular sample grid.")
    width, height = raw["width"], raw["height"]
    max_gap = 1.55 * raw["stride_frames"] / raw["fps"]
    spans, active = [], []

    def close():
        if len(active) >= 2:
            spans.append({"start": active[0]["time"], "end": active[-1]["time"],
                          "anchors": active.copy()})
        active.clear()

    for row in raw["predictions"]:
        if row["time"] < start or row["frame"] % raw["stride_frames"]:
            continue
        candidates = []
        for rim in row["rims"]:
            if rim["score"] < threshold:
                continue
            left, top, right, bottom = rim["xyxy"]
            x, y, w = (left + right) / (2 * width), (top + bottom) / (2 * height), (right - left) / width
            if 0 < x < 1 and 0 < y < 1 and 0 < w < 0.5:
                candidates.append((rim["score"], {"time": row["time"], "x": x, "y": y, "width": w}))
        if active:
            previous = active[-1]
            gap = row["time"] - previous["time"]
            crossed_cut = bisect_right(cuts, row["time"]) > bisect_right(cuts, previous["time"])
            if gap > max_gap or crossed_cut:
                close()
        if not candidates:
            close()
            continue
        chosen = max(candidates, key=lambda item: item[0])[1]
        if active:
            previous = active[-1]
            nearby = [
                item for item in candidates
                if abs(item[1]["x"] - previous["x"]) <= max(.05, .22 * gap)
                and abs(item[1]["y"] - previous["y"]) <= max(.035, .13 * gap)
                and .55 <= item[1]["width"] / previous["width"] <= 1.8
            ]
            if nearby:
                def continuity(item):
                    score, anchor = item
                    distance = math.hypot((anchor["x"] - previous["x"]) * width,
                                          (anchor["y"] - previous["y"]) * height)
                    return distance, -score

                chosen = min(nearby, key=continuity)[1]
            else:
                close()
        active.append(chosen)
    close()
    if not spans:
        raise ValueError("No continuous rim spans with at least two anchors.")
    return {"spans": spans}


def match_rims(expected, predicted):
    candidates = []
    for i, anchor in enumerate(expected):
        for j, detection in enumerate(predicted):
            left, top, right, bottom = detection["xyxy"]
            distance = math.hypot((left + right) / 2 - anchor["x"], (top + bottom) / 2 - anchor["y"])
            if distance <= 0.75 * anchor["width"]:
                candidates.append((distance / anchor["width"], distance, i, j))
    used_truth, used_predictions, matches = set(), set(), []
    for normalized, distance, i, j in sorted(candidates):
        if i not in used_truth and j not in used_predictions:
            used_truth.add(i)
            used_predictions.add(j)
            matches.append({"truth_index": i, "prediction_index": j,
                            "center_error_px": distance, "center_error_rim_widths": normalized})
    return matches


def summarize(frames):
    matched = [match for row in frames for match in row["matches"]]
    relevant = sum(len(row["expected"]) for row in frames)
    retrieved = sum(len(row["predicted"]) for row in frames)
    return {
        "frames": len(frames), "frames_without_rim": sum(not row["expected"] for row in frames),
        "expected_rims": relevant, "predicted_rims": retrieved, "matched": len(matched),
        "false_positives": retrieved - len(matched), "misses": relevant - len(matched),
        "precision": len(matched) / retrieved if retrieved else None,
        "recall": len(matched) / relevant if relevant else None,
        "median_center_error_px": median(row["center_error_px"] for row in matched) if matched else None,
        "median_center_error_rim_widths": median(row["center_error_rim_widths"] for row in matched) if matched else None,
    }


def assess(raw, labels, spans, threshold, split):
    fps, width, height = raw["fps"], raw["width"], raw["height"]
    all_rows = raw["predictions"]
    by_frame = {row["frame"]: row for row in all_rows}

    def compare(row, expected):
        predicted = [rim for rim in row["rims"] if rim["score"] >= threshold]
        return {"frame": row["frame"], "time": row["time"], "expected": expected,
                "predicted": predicted, "matches": match_rims(expected, predicted)}

    selected = [label for label in labels if split == "all" or label["split"] == split]
    reviewed = []
    for label in selected:
        row = by_frame.get(label["frame"])
        if row is None:
            raise ValueError(f"No prediction record for labeled frame {label['frame']}.")
        if label["status"] == "reviewed":
            reviewed.append(compare(row, label["rims"]) | {
                "group": label["group"], "requested_time": label["requested_time"], "note": label["note"],
            })
    interval_report = []
    for span in spans:
        frames = []
        for row in all_rows:
            if span["start"] <= row["time"] < span["end"]:
                x, y, rim_width = rim_at(span["anchors"], row["time"], width, height)
                frames.append(compare(row, [{"x": x, "y": y, "width": rim_width}]))
        # Other predicted rims are permissible in this approximate comparison.
        interval_report.append({"start": span["start"], "end": span["end"], "frames": len(frames),
                                "near_saved_center": sum(bool(row["matches"]) for row in frames),
                                "median_center_error_px": summarize(frames)["median_center_error_px"],
                                "median_center_error_rim_widths":
                                    summarize(frames)["median_center_error_rim_widths"]})
    sampled = [row for row in all_rows if raw["sample_fps"] and row["frame"] % raw["stride_frames"] == 0]
    hits = [any(rim["score"] >= threshold for rim in row["rims"]) for row in sampled]
    return {
        "split": split, "threshold": threshold, "match_radius_rim_widths": 0.75,
        "manual": summarize(reviewed),
        "manual_by_group": {name: summarize([row for row in reviewed if row["group"] == name])
                            for name in sorted({row["group"] for row in reviewed})},
        "ambiguous_samples": [entry for entry in selected if entry["status"] == "ambiguous"],
        "reviewed_frames": reviewed, "reference_intervals": interval_report,
        "regular_grid": {"frames": len(hits), "frames_with_detection": sum(hits),
                         "sample_fps_actual": fps / raw["stride_frames"] if sampled else None,
                         "hit_to_miss_or_miss_to_hit_transitions": sum(a != b for a, b in zip(hits, hits[1:]))},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest="command", required=True)
    detect = command.add_parser("detect", help="Save raw video-frame predictions.")
    detect.add_argument("video", type=Path)
    detect.add_argument("--weights", type=Path, required=True)
    detect.add_argument("--labels", type=Path)
    detect.add_argument("--sample-fps", type=float, default=1.0, help="Regular grid; 0 uses labeled frames only.")
    detect.add_argument("--from", dest="start", type=float, default=0, help="Start of the regular sample grid in seconds.")
    detect.add_argument("--batch-size", type=int, default=4)
    detect.add_argument("--device", default="cpu")
    detect.add_argument("--view", choices=["full", "upper"], default="full")
    detect.add_argument("--out", type=Path, required=True)
    evaluate = command.add_parser("evaluate", help="Compare raw predictions against held labels and saved anchors.")
    evaluate.add_argument("predictions", type=Path)
    evaluate.add_argument("--labels", type=Path, required=True)
    evaluate.add_argument("--spans", type=Path)
    evaluate.add_argument("--threshold", type=float, default=0.30)
    evaluate.add_argument("--split", choices=["all", "development", "holdout"], default="all")
    evaluate.add_argument("--out", type=Path, required=True)
    export = command.add_parser("export", help="Convert regular predictions into detector-compatible spans.")
    export.add_argument("predictions", type=Path)
    export.add_argument("--video", type=Path, required=True)
    export.add_argument("--from", dest="start", type=float, default=0)
    export.add_argument("--threshold", type=float, default=0.30)
    export.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        if hasattr(args, "start") and (not math.isfinite(args.start) or args.start < 0):
            raise ValueError("Start time must be finite and nonnegative.")
        if args.command == "detect":
            if not math.isfinite(args.sample_fps) or args.sample_fps < 0 or args.batch_size < 1:
                raise ValueError("Sample rate must be finite and nonnegative, and batch size positive.")
            if not args.weights.is_file():
                raise ValueError("Supply the local five-class checkpoint.")
            result = predict_video(args.video, args.weights, load(args.labels) if args.labels else [],
                                   args.device, args.sample_fps, args.batch_size, args.view, args.start)
        else:
            if not RAW_THRESHOLD <= args.threshold <= 1:
                raise ValueError("Threshold must be in the range allowed by the raw predictions.")
            raw = load(args.predictions)
            if args.command == "export":
                cuts = scene_cuts(args.video, args.start, raw["predictions"][-1]["time"], raw["fps"])
                result = export_spans(raw, cuts, args.threshold, args.start)
                print(f"Exported {len(result['spans'])} rim spans after screening {len(cuts)} scene changes.")
            else:
                result = assess(raw, load(args.labels), read_spans(args.spans) if args.spans else [],
                                args.threshold, args.split)
        save(args.out, result)
    except (KeyError, OSError, ValueError) as exc:
        parser.exit(1, f"Rim benchmark failed: {exc}\n")


if __name__ == "__main__":
    main()
