"""Publish an automatic player-event comparison into an existing video review."""

import argparse
from collections import Counter, defaultdict, deque
from html import escape
import json
import math
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from urllib.parse import quote

from .evaluate_auto_events import ATTRIBUTES, field_status, read_events
from .tracking_review import render_tracking_review


START = "<!-- AUTOMATIC-PLAYER-REVIEW-START -->"
END = "<!-- AUTOMATIC-PLAYER-REVIEW-END -->"
TRACKING_DATA = re.compile(r'(<script type="application/json" id="review-data">)(.*?)(</script>)', re.S)


def event_key(row):
    return tuple(row[key] for key in ("time", "kind", *ATTRIBUTES))


def comparison_rows(predictions, comparison):
    """Join scoring rows with machine evidence without changing either source."""
    if predictions.get("source") != "automatic" or predictions.get("video") != comparison.get("video"):
        raise ValueError("Prediction and evaluation must refer to the same video and be automatic.")
    remaining = defaultdict(deque)
    for index, row in enumerate(predictions["events"]):
        [normalized] = read_events([row], automatic=True)
        if normalized["kind"] in ("shot", "rebound"):
            remaining[event_key(normalized)].append(index)

    rows = [*comparison["details"], *(
        {"status": "outside", "prediction": row}
        for row in comparison["predictions_outside_reviewed_windows"] if row["kind"] != "control"
    )]
    joined = []
    for row in rows:
        prediction, reference = row.get("prediction"), row.get("reference")
        index = None
        if prediction:
            choices = remaining[event_key(prediction)]
            if not choices:
                raise ValueError("Evaluation does not match the supplied predictions.")
            index = choices.popleft()
        if row["status"] == "matched":
            verified = {key: field_status(reference[key], prediction[key]) for key in ATTRIBUTES}
            if row["attributes"] != verified:
                raise ValueError("Evaluation contains inconsistent field results.")
        joined.append((row, index))
    if any(remaining.values()):
        raise ValueError("Evaluation is missing automatic shot or rebound events.")
    return sorted(joined, key=lambda item: (item[0].get("reference") or item[0]["prediction"])["time"])


def player_status(row):
    if row["status"] != "matched":
        return {"missed": "Event missed", "extra": "Unmatched event", "outside": "Outside review"}[row["status"]]
    statuses = {row["attributes"][key] for key in ("team", "player")}
    if "wrong" in statuses:
        return "Wrong player"
    if "not_labeled" in statuses:
        return "Player unscored"
    if "unresolved" in statuses:
        return "Player unresolved"
    return "Right player"


def clock(when):
    minutes, milliseconds = divmod(round(when * 1000), 60_000)
    return f"{minutes}:{milliseconds / 1000:06.3f}"


def name(row):
    team = row["team"]
    player = row["player"]
    if not team and not player:
        return "Unresolved"
    return f"{team or 'Team unknown'} {'#' + player if player else '(number unknown)'}"


def outcome(row):
    label = row["result"] or "unresolved"
    points = row["attempt_points"]
    return f"{points} pt · {label}" if points is not None else label


def valid_time(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def overlay_evidence(predictions, tracking):
    """Convert machine actor boxes to the same frame clock as the rim and ball."""
    tracks_by_id = defaultdict(list)
    for group in predictions.get("track_sets", []):
        for track in group.get("tracks", []):
            size = group.get("frame_size") or [tracking["width"], tracking["height"]]
            tracks_by_id[track["track_id"]].append((size, track.get("observations", [])))

    evidence = {}
    fps = tracking["fps"]
    for index, event in enumerate(predictions["events"]):
        if event["kind"] not in ("shot", "rebound", "control"):
            continue
        origin = event.get("release_time") if event["kind"] == "shot" else event.get("control_time")
        origin = origin if valid_time(origin) else event["time"]
        frames = {}

        def add_box(when, box, size):
            if not valid_time(when) or not isinstance(box, (list, tuple)) or len(box) != 4:
                return
            if any(type(value) not in (int, float) or not math.isfinite(value) for value in box):
                return
            frame = round(when * fps)
            width, height = size
            x1, y1, x2, y2 = box
            if x2 > x1 and y2 > y1 and tracking["first"] <= frame < tracking["stop"]:
                frames[frame] = [x1 / width, y1 / height, x2 / width, y2 / height]

        if event.get("track_id") is not None:
            for size, observations in tracks_by_id[event["track_id"]]:
                for observation in observations:
                    when = observation.get("time")
                    if valid_time(when) and abs(when - origin) <= 1.25:
                        add_box(when, observation.get("bbox"), size)
        bbox_time = event.get("bbox_time")
        if valid_time(bbox_time) or not frames:
            add_box(bbox_time if valid_time(bbox_time) else origin, event.get("bbox"),
                    [tracking["width"], tracking["height"]])
        if frames:
            best = min(frames, key=lambda frame: abs(frame / fps - origin))
            evidence[index] = {"frame": best, "boxes": frames}
    return evidence


def playback_link(when, label, index, tracking, video_url):
    frame = round(when * tracking["fps"])
    if tracking["first"] <= frame < tracking["stop"]:
        query = f"?at={when:.6f}"
        if index is not None:
            query += f"&amp;event={index}"
        href = "tracking-review.html" + query
    else:
        href = f"{video_url}#t={when:.6f}"
    return f'<a href="{href}">{label}</a>'


def timeline_inputs(predictions):
    """Link timeline phases to the exact program event or observed control."""
    events = list(predictions["events"])
    releases = {}
    controls = {}
    for index, event in enumerate(events):
        if event["kind"] == "shot":
            releases[event.get("possession_id")] = index
        elif event["kind"] in ("rebound", "control"):
            controls[event.get("possession_id")] = index
    for control in predictions.get("controls", []):
        possession = control["possession_id"]
        if possession not in controls:
            controls[possession] = len(events)
            events.append(control)
    phases = [
        (phase, (controls if phase["kind"] == "post_shot_control" else releases).get(phase.get("possession_id")))
        for phase in predictions.get("phases", [])
    ]
    return events, phases


def timeline_html(events, phases, tracking, video_url):
    if not phases:
        return ""
    labels = {
        "pre_release_control": "Control before release",
        "shot_flight": "Shot flight",
        "post_shot_control": "Control after shot",
    }
    items = []
    for phase, index in phases:
        kind = phase["kind"]
        if kind not in labels:
            continue
        when = phase["time"]
        link = playback_link(when, clock(when), index, tracking, video_url)
        event = events[index] if index is not None else {}
        who = name({"team": event.get("team") or phase.get("team"), "player": event.get("player")})
        if kind == "shot_flight":
            who = "—"
        label = labels[kind]
        if kind == "post_shot_control" and event.get("kind") != "rebound":
            label = "Control only"
        items.append(
            f'<tr><td class="time-cell">{link}</td><td>{escape(str(phase.get("possession_id", "—")))}</td>'
            f'<td>{label}</td><td>{escape(who)}</td></tr>'
        )
    if not items:
        return ""
    return f"""<details>
<summary>Possession timeline</summary>
<p>Observed control and shot flight. A control-only row is left out of the rebound count.</p>
<div class="table-scroll" tabindex="0" aria-label="Possession timeline table">
<table><thead><tr><th scope="col">Video time</th><th scope="col">Possession</th>
<th scope="col">Phase</th><th scope="col">Program jersey</th></tr></thead>
<tbody>{''.join(items)}</tbody></table></div></details>"""


def frozen_event(row):
    return (row["time"], row["kind"], row["result"], row["attempt_points"]) if row else None


def benchmark_row_key(row):
    return (event_key(row["reference"]) if row.get("reference") else None,
            frozen_event(row.get("prediction")), row["status"])


def benchmark_html(methods, events, evidence, tracking, video_url, tolerance):
    if not methods:
        return ""

    scores = []
    detail_rows = []
    method_headers = []
    for method in methods:
        label = escape(method["label"])
        method_headers.append(f'<th scope="col">{label}</th>')
        reviewed = [row for row, _ in method["rows"] if row.get("reference")]
        grouped = defaultdict(deque)
        for row in reviewed:
            grouped[benchmark_row_key(row)].append(row)
        detail_rows.append(grouped)
        totals = Counter((row["reference"]["kind"], player_status(row)) for row in reviewed)
        groups = [(kind, caption) for kind, caption in (("shot", "Shots"), ("rebound", "Rebounds"))
                  if any(row["reference"]["kind"] == kind for row in reviewed)]
        score_rows = []
        for index, (kind, caption) in enumerate(groups):
            cells = "".join(f'<td class="count-cell">{totals[kind, status]}</td>' for status in
                            ("Right player", "Wrong player", "Player unresolved", "Event missed", "Player unscored"))
            heading = (f'<th scope="rowgroup" rowspan="{len(groups)}">{label}<small>'
                    f'<a href="{method["predictions_url"]}">Export</a> · '
                    f'<a href="{method["evaluation_url"]}">Scores</a></small></th>') if index == 0 else ""
            score_rows.append(f'<tr>{heading}<th scope="row">{caption}</th>{cells}</tr>')
        if score_rows:
            scores.append(f'<tbody>{"".join(score_rows)}</tbody>')

    details = defaultdict(list)
    for selected, index in methods[-1]["rows"]:
        reference = selected.get("reference")
        if not reference:
            continue
        prediction = selected.get("prediction")
        when = (prediction or reference)["time"]
        control = None
        if reference["kind"] == "rebound" and not prediction:
            nearby = [(number, event) for number, event in enumerate(events) if event["kind"] == "control"
                      and abs(event["time"] - when) <= tolerance]
            if nearby:
                index, control = min(nearby, key=lambda pair: abs(pair[1]["time"] - when))
                when = control["time"]
        actor = evidence.get(index)
        link = playback_link(when, clock(when), index, tracking, video_url)
        player_link = playback_link(actor["frame"] / tracking["fps"], "Player frame", index,
                                    tracking, video_url) if actor else ""
        values = []
        for method, rows in zip(methods, detail_rows, strict=True):
            row = rows[benchmark_row_key(selected)].popleft()
            observed = row.get("prediction")
            value = name(observed) if observed else "No event"
            status = player_status(row)
            if control:
                matching_control = method["controls"].get(control["time"])
                if matching_control:
                    value = name(matching_control)
                    status = "Control only · event missed"
            values.append(f'<td>{escape(value)}<small>{status}</small></td>')
        details[reference["kind"]].append(
            f'<tr><td class="time-cell">{link}{f"<small>{player_link}</small>" if player_link else ""}</td>'
            f'<td>{escape(name(reference))}</td>{"".join(values)}</tr>')

    event_tables = []
    for kind, caption in (("rebound", "Reviewed rebounds"), ("shot", "Reviewed shots")):
        if not details[kind]:
            continue
        table = (f'<div class="table-scroll" tabindex="0" aria-label="{caption} comparison table">'
                 f'<table class="method-detail"><caption>{caption} · clip time</caption><thead><tr><th scope="col">Evidence</th>'
                 f'<th scope="col">Reviewed player</th>{"".join(method_headers)}</tr></thead>'
                 f'<tbody>{"".join(details[kind])}</tbody></table></div>')
        event_tables.append(table if kind == "rebound" else f'<details><summary>{caption}</summary>{table}</details>')
    return f"""<section id="jersey-rerun-comparison">
<h3>Jersey recognition comparison</h3>
<p>Each run uses the same shot and rebound events and independent labels. Right player requires both team and number.</p>
<div class="table-scroll" tabindex="0" aria-label="Identity scores by run table">
<table><caption>Identity scores by run</caption><thead><tr><th scope="col">Run</th><th scope="col">Events</th>
<th scope="col" class="count-cell">Right</th><th scope="col" class="count-cell">Wrong</th>
<th scope="col" class="count-cell">Unresolved</th><th scope="col" class="count-cell">Missed</th>
<th scope="col" class="count-cell">Unscored</th></tr></thead>{''.join(scores)}</table></div>
{''.join(event_tables)}
</section>"""


def review_html(rows, evidence, comparison, tracking, video_url, predictions_url, evaluation_url, timeline,
                benchmark=""):
    counts = Counter()
    items = []
    for row, index in rows:
        reference, prediction = row.get("reference"), row.get("prediction")
        event = reference or prediction
        status = player_status(row)
        kind = event["kind"]
        if reference:
            counts[kind, "total"] += 1
            counts[kind, status] += 1

        when = prediction["time"] if prediction else reference["time"]
        link = playback_link(when, clock(when), index, tracking, video_url)
        actor = evidence.get(index)
        player_link = playback_link(actor["frame"] / tracking["fps"], "Player frame",
                                    index, tracking, video_url) if actor else ""
        items.append(
            f'<tr><td class="time-cell">{link}{f"<small>{player_link}</small>" if player_link else ""}</td>'
            f'<td>{kind.capitalize()}</td>'
            f'<td>{escape(name(prediction)) if prediction else "No event"}'
            f'{f"<small>{escape(outcome(prediction))}</small>" if prediction else ""}</td>'
            f'<td>{escape(name(reference)) if reference else "—"}'
            f'{f"<small>{escape(outcome(reference))}</small>" if reference else ""}</td>'
            f'<td>{status}</td></tr>'
        )
    summary = "".join(
        f'<li><strong>{kind.capitalize()}s</strong> · '
        f'{counts[kind, "Right player"]} of {counts[kind, "total"]} right player'
        f' · {counts[kind, "Wrong player"]} wrong'
        f' · {counts[kind, "Player unresolved"]} unresolved'
        f' · {counts[kind, "Event missed"]} missed</li>'
        for kind in ("shot", "rebound") if counts[kind, "total"]
    )
    result_summary = f'<ul>{summary}</ul>' if summary else '<p>No reviewed player events.</p>'
    tolerance = float(comparison["timestamp_tolerance_seconds"])
    return f"""{START}
<div class="event-evidence" id="automatic-player-review">
<h2>Automatic player attribution</h2>
<p>Right player requires the correct team and jersey number. The reviewed column comes from independent video labels used for scoring. Matching allows {tolerance:g} seconds of timestamp difference.</p>
{result_summary}
{benchmark}
<p><a href="{predictions_url}">Automatic event export</a> ·
<a href="{evaluation_url}">Evaluation JSON</a></p>
<div class="table-scroll" tabindex="0" aria-label="Automatic player attribution results table">
<table><caption>Shots and rebounds · time from the start of the clip</caption>
<thead><tr><th scope="col">Time and evidence</th><th scope="col">Event</th><th scope="col">Program</th>
<th scope="col">Reviewed</th><th scope="col">Player check</th></tr></thead>
<tbody>{''.join(items) or '<tr><td colspan="5">No shot or rebound events.</td></tr>'}</tbody></table></div>
{timeline}
</div>
{END}"""


def relative_url(path, directory):
    return escape(quote(Path(os.path.relpath(path, directory)).as_posix()), quote=True)


def benchmark_method(label, predictions_file, evaluation_file, predictions, rows, directory):
    controls = read_events([row for row in (*predictions["events"], *predictions.get("controls", []))
                            if row["kind"] == "control"], automatic=True)
    return {"label": label, "rows": rows, "controls": {row["time"]: row for row in controls},
            "predictions_url": relative_url(predictions_file, directory),
            "evaluation_url": relative_url(evaluation_file, directory)}


def publish(review_directory, predictions_file, evaluation_file, video, comparisons=(),
            selected_label="Selected run"):
    predictions = json.loads(predictions_file.read_text(encoding="utf-8"))
    evaluation = json.loads(evaluation_file.read_text(encoding="utf-8"))
    if video.name != predictions.get("video") or not video.is_file():
        raise ValueError("Supply the existing video named in the prediction export.")
    rows = comparison_rows(predictions, evaluation)
    methods = []
    if comparisons:
        if not selected_label.strip():
            raise ValueError("Give the selected run a label.")
        frozen = Counter(benchmark_row_key(row) for row, _ in rows)
        labels = {selected_label.casefold()}
        for label, raw_file, scores_file in comparisons:
            if not label.strip() or label.casefold() in labels:
                raise ValueError("Give each comparison run a distinct label.")
            labels.add(label.casefold())
            raw = json.loads(raw_file.read_text(encoding="utf-8"))
            scores = json.loads(scores_file.read_text(encoding="utf-8"))
            other_rows = comparison_rows(raw, scores)
            if (raw["video"] != predictions["video"]
                    or Counter(benchmark_row_key(row) for row, _ in other_rows) != frozen
                    or scores["reviewed_windows"] != evaluation["reviewed_windows"]
                    or scores["timestamp_tolerance_seconds"] != evaluation["timestamp_tolerance_seconds"]):
                raise ValueError(f"{label} must use the same frozen events and reviewed reference.")
            methods.append(benchmark_method(label, raw_file, scores_file, raw, other_rows, review_directory))
        methods.append(benchmark_method(selected_label, predictions_file, evaluation_file,
                                        predictions, rows, review_directory))
    tracking_file = review_directory / "tracking-review.html"
    tracking_page = tracking_file.read_text(encoding="utf-8")
    match = TRACKING_DATA.search(tracking_page)
    if match is None or not (review_directory / "tracking-review-footage.mp4").is_file():
        raise ValueError("The existing review must include frame-aligned tracking data and footage.")
    tracking = json.loads(match[2])
    if tracking.get("video", video.name) != video.name:
        raise ValueError("The existing tracking review refers to another video.")
    events, phases = timeline_inputs(predictions)
    evidence = overlay_evidence({**predictions, "events": events}, tracking)
    tracking["player_evidence"] = evidence
    main_file = review_directory / "review.html"
    main_page = main_file.read_text(encoding="utf-8")
    video_url = relative_url(video, review_directory)
    fragment = review_html(rows, evidence, evaluation, tracking, video_url,
                           relative_url(predictions_file, review_directory),
                           relative_url(evaluation_file, review_directory),
                           timeline_html(events, phases, tracking, video_url),
                           benchmark_html(methods, events, evidence, tracking, video_url,
                                          float(evaluation["timestamp_tolerance_seconds"])))
    if START in main_page and END in main_page:
        before, _, rest = main_page.partition(START)
        _, _, after = rest.partition(END)
        main_page = before + fragment + after
    else:
        source = '<div class="source"'
        if source not in main_page:
            raise ValueError("Could not find the source video section in the existing review.")
        main_page = main_page.replace(source, fragment + "\n" + source, 1)

    with TemporaryDirectory(prefix=".player-review-", dir=review_directory) as stage:
        staged = Path(stage)
        staged_tracking = staged / tracking_file.name
        staged_main = staged / main_file.name
        staged_tracking.write_text(render_tracking_review(tracking), encoding="utf-8")
        staged_main.write_text(main_page, encoding="utf-8")
        staged_tracking.replace(tracking_file)
        staged_main.replace(main_file)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-dir", required=True, type=Path)
    parser.add_argument("--predictions", required=True, type=Path)
    parser.add_argument("--evaluation", required=True, type=Path)
    parser.add_argument("--video", required=True, type=Path)
    parser.add_argument("--compare", nargs=3, action="append", default=[],
                        metavar=("LABEL", "PREDICTIONS", "EVALUATION"),
                        help="Add a separately scored run using the same events. Repeat to compare more runs.")
    parser.add_argument("--selected-label", default="Selected run", help="Label for the main run in the comparison.")
    args = parser.parse_args()
    try:
        comparisons = [(label, Path(raw), Path(scores)) for label, raw, scores in args.compare]
        publish(args.review_dir, args.predictions, args.evaluation, args.video,
                comparisons, args.selected_label)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
