"""Compare independent manual labels and shot candidates using video timestamps."""
import argparse
import csv
import json
import math
from pathlib import Path

RESULTS = {"made", "missed", "unknown"}


def load(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = [(float(row["time"]), row["result"].strip().lower()) for row in csv.DictReader(file)]
    if any(not math.isfinite(t) or t < 0 or result not in RESULTS for t, result in rows):
        raise ValueError("The CSV must contain valid video times in seconds and a result of made, missed, or unknown.")
    return sorted(rows)


def match(truth, predictions, tolerance):
    # Maximize one-to-one matches first, then minimize total timestamp error.
    n, m = len(truth), len(predictions)
    scores = [[(0, 0.0)] * (m + 1) for _ in range(n + 1)]
    steps = [[None] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            options = [(scores[i - 1][j], "truth"), (scores[i][j - 1], "prediction")]
            delta = abs(truth[i - 1][0] - predictions[j - 1][0])
            if delta <= tolerance:
                count, neg_error = scores[i - 1][j - 1]
                options.append(((count + 1, neg_error - delta), "match"))
            scores[i][j], steps[i][j] = max(options, key=lambda item: item[0])
    pairs = []
    i, j = n, m
    while i and j:
        step = steps[i][j]
        if step == "match":
            pairs.append((i - 1, j - 1))
        i -= step != "prediction"
        j -= step != "truth"
    return list(reversed(pairs))


def ratio(a, b):
    return round(a / b, 4) if b else None


def evaluate(truth, predictions, tolerance):
    pairs = match(truth, predictions, tolerance)
    counts = {"correct": 0, "wrong": 0, "abstained": 0, "unlabeled": 0}
    used_truth = {i for i, _ in pairs}
    used_predictions = {j for _, j in pairs}
    differences = []
    for i, j in pairs:
        expected, predicted = truth[i], predictions[j]
        if expected[1] == "unknown":
            status = "unlabeled"
        elif predicted[1] == "unknown":
            status = "abstained"
        else:
            status = "correct" if expected[1] == predicted[1] else "wrong"
        counts[status] += 1
        if status in {"wrong", "abstained"}:
            differences.append({"status": status, "truth": expected, "prediction": predicted})
    differences.extend({"status": "missing", "truth": row} for i, row in enumerate(truth) if i not in used_truth)
    differences.extend({"status": "extra", "prediction": row} for j, row in enumerate(predictions) if j not in used_predictions)
    labeled = sum(result != "unknown" for _, result in truth)
    return {
        "tolerance_seconds": tolerance, "manual_events": len(truth), "candidates": len(predictions),
        "matched_events": len(pairs), "detection_precision": ratio(len(pairs), len(predictions)),
        "detection_recall": ratio(len(pairs), len(truth)), "matched_outcomes": counts,
        "outcome_accuracy_when_decided": ratio(counts["correct"], counts["correct"] + counts["wrong"]),
        "end_to_end_correct_outcome_rate": ratio(counts["correct"], labeled),
        "differences": sorted(differences, key=lambda row: (row.get("truth") or row["prediction"])[0]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("truth", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--within", type=float, default=0.75)
    parser.add_argument("--diagnostics", type=Path, help="Also compute metrics inside analyzed intervals.")
    args = parser.parse_args()
    if not math.isfinite(args.within) or args.within <= 0:
        parser.error("--within must be a positive finite number")
    try:
        truth, predictions = load(args.truth), load(args.predictions)
        report = {"whole_labeled_input": evaluate(truth, predictions, args.within)}
        if args.diagnostics:
            spans = json.loads(args.diagnostics.read_text(encoding="utf-8"))["spans"]

            def in_scope(row):
                return any(span["start"] <= row[0] < span["end"] for span in spans)

            report["analyzed_intervals"] = evaluate(
                [row for row in truth if in_scope(row)], [row for row in predictions if in_scope(row)], args.within,
            )
            report["manual_events_outside_analyzed_intervals"] = sum(not in_scope(row) for row in truth)
        print(json.dumps(report, ensure_ascii=False, indent=2))
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
