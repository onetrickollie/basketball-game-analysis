"""Merge independent automatic jersey reads on a shared possession timeline."""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from .actor_jersey import enrich_timeline, strong_vote


JERSEY_FIELDS = {
    "player", "jersey_number_source", "jersey_evidence", "pose_number_evidence",
    "jersey_patches", "jersey_track", "reader",
}


def underlying_event(event):
    return {key: value for key, value in event.items() if key not in JERSEY_FIELDS}


def decide(learned, vision):
    learned_player, visual_player = learned.get("player"), vision.get("player")
    if learned_player and visual_player:
        if learned_player == visual_player:
            return learned_player, "learned and Vision readers agree"
        return None, "the accepted jersey reads disagree"

    learned_fabric = strong_vote(learned.get("jersey_evidence"))
    learned_pose = strong_vote(learned.get("pose_number_evidence"))
    visual_vote = strong_vote(vision.get("jersey_evidence"))
    if visual_player:
        if learned_fabric == visual_player:
            return visual_player, "Vision read confirmed by learned color-crop votes"
        if any(value is not None and value != visual_player for value in (learned_fabric, learned_pose)):
            return None, "a strong learned vote contradicts the Vision read"
        return visual_player, "accepted Vision read with no strong learned contradiction"
    if learned_player:
        if visual_vote is not None and visual_vote != learned_player:
            return None, "a strong Vision vote contradicts the learned read"
        repeated_number_boxes = any(row["number"] == learned_player and row.get("detector_frames", 0) >= 2
                                    for row in learned.get("jersey_evidence", []))
        if not repeated_number_boxes and learned_fabric != learned_player:
            return None, "learned pose read lacks repeated color or independent Vision evidence"
        return learned_player, "accepted learned read with no strong Vision contradiction"
    return None, "neither reader met its jersey threshold"


def merge_records(events, learned, vision):
    records = []
    for event, model_vote, vision_vote in zip(events, learned, vision, strict=True):
        if not (underlying_event(event) == underlying_event(model_vote) == underlying_event(vision_vote)):
            raise ValueError("Jersey reports changed a possession event.")
        track_id = model_vote.get("jersey_track")
        if track_id != vision_vote.get("jersey_track"):
            raise ValueError("Jersey readers tied an event to different tracks.")
        if track_id is None and (model_vote.get("player") or vision_vote.get("player")):
            raise ValueError("Jersey readers cannot return an identity without a linked track.")
        player, reason = decide(model_vote, vision_vote)
        records.append({
            **event, "player": player, "jersey_track": track_id,
            "jersey_number_source": "automatic" if player else "unresolved",
            "jersey_resolution_reason": reason,
            "jersey_readers": {name: {key: value for key, value in vote.items() if key in JERSEY_FIELDS}
                               for name, vote in (("learned", model_vote), ("vision", vision_vote))},
        })
    return records


def merge(timeline, learned, vision):
    for report in (timeline, learned, vision):
        if report.get("source") != "automatic" or report.get("video") != timeline.get("video"):
            raise ValueError("Jersey readers must use the same automatic timeline and video.")
        if report.get("track_sets") != timeline.get("track_sets"):
            raise ValueError("Jersey readers must use identical machine player tracks.")
    records = merge_records(timeline["events"], learned["events"], vision["events"])
    if "controls" in timeline:
        controls = merge_records(timeline["controls"], learned["controls"], vision["controls"])
        timeline = {**timeline, "controls": controls}
    return enrich_timeline(timeline, records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("timeline", type=Path)
    parser.add_argument("learned", type=Path)
    parser.add_argument("vision", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        payloads = [json.loads(path.read_text(encoding="utf-8")) for path in (args.timeline, args.learned, args.vision)]
        result = merge(*payloads)
        with NamedTemporaryFile(mode="w", dir=args.out.parent, encoding="utf-8", delete=False) as output:
            pending = Path(output.name)
            try:
                json.dump(result, output, indent=2, allow_nan=False)
                output.write("\n")
                output.flush()
                pending.replace(args.out)
            finally:
                pending.unlink(missing_ok=True)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
