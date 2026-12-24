"""Generate a silent, frame-aligned review from saved tracking diagnostics."""
import json
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


TEMPLATE = Path(__file__).parent / "web" / "tracking_review.html"


def review_data(video, spans, diagnostics, events, rim_at):
    import cv2

    capture = cv2.VideoCapture(str(video))
    try:
        if not capture.isOpened():
            raise ValueError("Unable to open tracking review video.")
        fps = capture.get(cv2.CAP_PROP_FPS)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        capture.release()
    if not math.isfinite(fps) or fps <= 0 or min(width, height, count) <= 0:
        raise ValueError("Unable to read tracking review video geometry or frame count.")
    if len(spans) != len(diagnostics) or not all(
        span["start"] == summary["start"] and span["end"] == summary["end"]
        and len(span["anchors"]) == summary["anchors"]
        and span["anchors"] == summary.get("rim_anchors", span["anchors"])
        for span, summary in zip(spans, diagnostics)
    ):
        raise ValueError("Tracking review requires the same --spans file used for the saved run.")
    if not all("tracking" in summary for summary in diagnostics):
        raise ValueError("Tracking data is missing. Use --trace-tracking or --tracking-review when running inference.")

    first = max(0, math.floor(spans[0]["start"] * fps) - math.ceil(fps))
    stop = min(count, math.ceil(spans[-1]["end"] * fps) + math.ceil(fps))
    rims = {}
    samples = {}
    shots = []

    def project(points, anchors):
        projected = []
        for point in points:
            time = point["time"]
            x, y, rim_width = rim_at(anchors, time, width, height)
            projected.append([round(time * fps), (x + point["x"] * rim_width) / width,
                              (y + point["y"] * rim_width) / height])
        return projected

    def add_samples(records, field, anchors):
        for sample in records:
            frame = round(sample["time"] * fps)
            entry = samples.setdefault(frame, {})
            entry.setdefault(field, []).extend(project(sample["detections"], anchors))

    for span, summary in zip(spans, diagnostics):
        anchors = span["anchors"]
        anchor_frames = {round(anchor["time"] * fps) for anchor in anchors}
        start = max(first, math.ceil(span["start"] * fps))
        end = min(stop - 1, math.floor(span["end"] * fps))
        for frame in sorted(set(range(start, end + 1)) | anchor_frames):
            if first <= frame < stop:
                rim = rim_at(anchors, frame / fps, width, height)
                rims[frame] = [rim[0] / width, rim[1] / height, rim[2] / width, frame in anchor_frames]
        add_samples(summary["tracking"]["samples"], "main", anchors)
        for attempt in summary.get("rim_outcome_pass", []):
            add_samples(attempt.get("samples", []), "zoom", anchors)

    for event in events:
        number = event["span"]
        if not 1 <= number <= len(spans):
            raise ValueError("Saved shot refers to an invalid analysis span.")
        shots.append({"frame": round(event["time"] * fps), "time": event["time"],
                      "result": event["result"], "trace": project(event["trace"], spans[number - 1]["anchors"])})
    return {"video": video.name, "first": first, "stop": stop, "fps": fps, "width": width, "height": height,
            "rims": rims, "samples": samples, "shots": shots}


def render_tracking_review(data):
    embedded = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    return TEMPLATE.read_text(encoding="utf-8").replace("__TRACKING_REVIEW_DATA__", embedded)


def write_tracking_review(video, output, spans, diagnostics, events, rim_at):
    data = review_data(video, spans, diagnostics, events, rim_at)
    page = render_tracking_review(data)
    # Rebuild preview timestamps from the same frame-index clock used by inference.
    # The original stream may have an audio-led offset or uneven frame time stamps.
    vf = (f"trim=start_frame={data['first']}:end_frame={data['stop']},"
          f"settb=AVTB,setpts=N/({data['fps']:.12g}*TB),"
          "scale=w='trunc(min(iw,1280)/2)*2':h=-2")
    with TemporaryDirectory(prefix=".tracking-review-", dir=output) as temp:
        staged = Path(temp)
        preview = staged / "tracking-review-footage.mp4"
        subprocess.run([
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
            "-i", str(video), "-map", "0:v:0", "-an", "-vf", vf, "-fps_mode", "passthrough",
            "-enc_time_base", "1:90000", "-video_track_timescale", "90000",
            "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(preview),
        ], check=True)
        (staged / "tracking-review.html").write_text(page, encoding="utf-8")
        preview.replace(output / preview.name)
        (staged / "tracking-review.html").replace(output / "tracking-review.html")
