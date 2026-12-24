"""Read jersey candidates only when their text belongs to the linked actor's torso."""

import argparse
from bisect import bisect_left
from dataclasses import dataclass
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from .actor_jersey import (
    Patch, actor_track, choose_vision_jersey, compile_vision, enrich_timeline,
    fabric_patches, read_vision, track_frames, vision_image,
)


@dataclass(frozen=True)
class Crop:
    patch: Patch
    image_to_video: np.ndarray


def torso(observation):
    joints = observation.get("joints")
    if not joints or len(joints) < 13:
        return None
    points = np.asarray([joints[index] for index in (5, 6, 11, 12)], dtype=np.float32)
    if points.shape != (4, 3) or points[:, 2].min() < .55:
        return None
    shoulders, hips = points[:2, :2], points[2:, :2]
    middle = (shoulders + hips) / 2
    if np.linalg.norm(middle[1] - middle[0]) < 6:
        return None
    if np.linalg.norm(shoulders.mean(axis=0) - hips.mean(axis=0)) < 14:
        return None
    return points[:, :2]


def body_polygon(points, top=-.06, bottom=1.02, margin=.11):
    shoulders, hips = points[:2], points[2:]
    upper = shoulders + top * (hips - shoulders)
    lower = shoulders + bottom * (hips - shoulders)
    for edge in (upper, lower):
        spread = (edge[1] - edge[0]) * margin
        edge[0] -= spread
        edge[1] += spread
    return cv2.convexHull(np.stack([*upper, *lower])).reshape(-1, 2)


def poses_for(track):
    result = []
    for observation in track["observations"]:
        shape = torso(observation)
        if shape is not None:
            result.append((observation["time"], shape))
    return result


def pose_at(poses, time, fps):
    index = bisect_left(poses, time, key=lambda pose: pose[0])
    preceding = poses[index - 1] if index else None
    following = poses[index] if index < len(poses) else None
    if preceding is not None and following is not None:
        left, first = preceding
        right, second = following
        displacement = np.linalg.norm(first.mean(axis=0) - second.mean(axis=0))
        scale = np.linalg.norm(first[:2].mean(axis=0) - first[2:].mean(axis=0))
        if right - left <= .12 and displacement <= .45 * scale:
            return first + (second - first) * ((time - left) / (right - left))
    closest = min((pose for pose in (preceding, following) if pose is not None),
                  key=lambda pose: abs(pose[0] - time), default=None)
    if closest is not None and abs(closest[0] - time) <= .51 / fps:
        return closest[1]
    return None


def proportion(polygon, target):
    area = cv2.contourArea(polygon)
    if area <= 0:
        return 0.
    common, _ = cv2.intersectConvexConvex(polygon, target)
    return min(1., common / area)


def owns(polygon, target, neighbors):
    own = proportion(polygon, target)
    rival = max((proportion(polygon, other) for other in neighbors), default=0.)
    return own >= .66 and rival <= .38 and own - rival >= .34


def variants(frame_index, image, mapping, box, method, team):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blue, green, red = np.moveaxis(image.astype(np.float32), 2, 0)
    color = red - .5 * (blue + green) if team == "White" else .65 * red + .35 * green - .32 * blue
    images = [gray]
    low, high = np.percentile(color, [8, 96])
    if high - low >= 28:
        images.append(np.uint8(255 * (1 - np.clip((color - low) / (high - low), 0, 1))))
    for image in images:
        ready = vision_image(image)
        scale_x = image.shape[1] / (ready.shape[1] - 18)
        scale_y = image.shape[0] / (ready.shape[0] - 18)
        undo = np.array([[scale_x, 0, -9 * scale_x], [0, scale_y, -9 * scale_y], [0, 0, 1]])
        yield Crop(Patch(frame_index, box, method, ready), mapping @ undo)


def actor_crops(frame, index, box, team, points, owner):
    shoulders, hips = points[:2], points[2:]
    if shoulders[0, 0] > shoulders[1, 0]:
        shoulders, hips = shoulders[::-1], hips[::-1]
    for top, bottom in ((-.05, .64), (.09, .86)):
        upper = shoulders + top * (hips - shoulders)
        lower = shoulders + bottom * (hips - shoulders)
        for edge in (upper, lower):
            expansion = (edge[1] - edge[0]) * .16
            edge[0] -= expansion
            edge[1] += expansion
        quad = np.float32([*upper, *lower])
        if cv2.contourArea(cv2.convexHull(quad)) < 85:
            continue
        to_crop = cv2.getPerspectiveTransform(quad, np.float32([[0, 0], [127, 0], [0, 95], [127, 95]]))
        image = cv2.warpPerspective(frame, to_crop, (128, 96))
        yield from variants(index, image, np.linalg.inv(to_crop), box, "vision torso", team)
    for patch in fabric_patches(frame, index, box, team)[:6]:
        x1, y1, x2, y2 = patch.box
        hull = np.float32([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])
        if proportion(hull, owner) < .35:
            continue
        mapping = np.array([[1, 0, x1], [0, 1, y1], [0, 0, 1]])
        yield from variants(index, patch.image, mapping, patch.box, "fabric", team)


def stable_track(track, when):
    observations = track["observations"]
    pivot = min(range(len(observations)), key=lambda index: abs(observations[index]["time"] - when))
    start, end = pivot, pivot
    for direction in (-1, 1):
        current = pivot
        while 0 <= current + direction < len(observations):
            left, right = observations[current], observations[current + direction]
            gap = abs(left["time"] - right["time"])
            if gap > .13 or abs(right["time"] - when) > 1.15:
                break
            first, second = np.asarray(left["bbox"]), np.asarray(right["bbox"])
            height = first[3] - first[1]
            shift = np.linalg.norm((first[:2] + first[2:] - second[:2] - second[2:]) / 2)
            if shift > .24 * height:
                break
            current += direction
        if direction < 0:
            start = current
        else:
            end = current
    return {**track, "observations": observations[start:end + 1]}


def scan(capture, fps, track, group, event, executable):
    when = event.get("bbox_time", event.get("release_time", event["time"]))
    stable = stable_track(track, when)
    observations = poses_for(stable)
    other_poses = [poses_for(other) for other in group["tracks"] if other["track_id"] != track["track_id"]]
    owners, crops = {}, []
    for index, frame, box, _ in track_frames(capture, stable, fps, 48):
        points = pose_at(observations, index / fps, fps)
        if points is None:
            continue
        owner = body_polygon(points)
        neighbors = []
        for poses in other_poses:
            other = pose_at(poses, index / fps, fps)
            if other is not None and np.linalg.norm(other.mean(axis=0) - points.mean(axis=0)) < 170:
                neighbors.append(body_polygon(other))
        owners[index] = owner, neighbors
        team = event.get("team") or track.get("team")
        crops.extend(actor_crops(frame, index, box, team, points, owner))
    patches = [crop.patch for crop in crops]
    raw = read_vision(patches, executable) if patches else []
    checked = []
    for reading in raw:
        crop = crops[reading["patch"]]
        height, width = crop.patch.image.shape[:2]
        x1, y1, x2, y2 = reading["bounds"]
        text = np.float32([[x1 * width, y1 * height], [x2 * width, y1 * height],
                           [x2 * width, y2 * height], [x1 * width, y2 * height]])
        hull = cv2.convexHull(cv2.perspectiveTransform(text[None], crop.image_to_video)[0]).reshape(-1, 2)
        owner, neighbors = owners[crop.patch.frame]
        checked.append({**reading, "frame": crop.patch.frame, "time": round(crop.patch.frame / fps, 6),
                        "method": crop.patch.method, "owned": owns(hull, owner, neighbors),
                        "torso_fraction": round(proportion(hull, owner), 4),
                        "rival_fraction": round(max((proportion(hull, other) for other in neighbors), default=0.), 4)})
    number, evidence = choose_vision_jersey(patches, [row for row in checked if row["owned"]], fps)
    return number, evidence, checked, len(patches)


def run(video, data):
    if data.get("source") != "automatic" or data.get("video") != video.name:
        raise ValueError("Use automatic player tracks from the same video.")
    tracks = data["track_sets"]
    if any(group["video"] != video.name or any(track.get("number_anchor") or
           track.get("number_source") == "manual_anchor" for track in group["tracks"]) for group in tracks):
        raise ValueError("Manual player anchors cannot be used for jersey inference.")
    capture = cv2.VideoCapture(str(video))
    fps = capture.get(cv2.CAP_PROP_FPS)
    if not capture.isOpened() or fps <= 0:
        raise ValueError(f"Cannot read {video}")
    records, evidence, cache = [], [], {}
    try:
        with TemporaryDirectory(prefix="courtvision-ownership-") as directory:
            executable = compile_vision(directory)
            for event in (*data["events"], *data.get("controls", [])):
                match = actor_track(event, tracks)
                result = {**event, "player": None, "jersey_number_source": "no unambiguous player track"}
                if match is not None:
                    group, track = match
                    key = (id(group), track["track_id"], event.get("bbox_time", event["time"]))
                    if key not in cache:
                        cache[key] = scan(capture, fps, track, group, event, executable)
                    number, votes, raw, count = cache[key]
                    result.update(player=number, jersey_number_source="automatic" if number else "unresolved",
                                  jersey_evidence=votes, jersey_track=track["track_id"], reader="ownership-vision",
                                  jersey_patches=count)
                    evidence.append({"kind": event["kind"], "time": event["time"], "track": track["track_id"],
                                     "player": number, "votes": votes, "readings": raw})
                    print(f'{event["kind"]} {event["time"]:.3f} track {track["track_id"]}: {number} {votes}', flush=True)
                records.append(result)
    finally:
        capture.release()
    event_count = len(data["events"])
    return enrich_timeline({**data, "controls": records[event_count:]}, records[:event_count]), evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("timeline", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    args = parser.parse_args()
    result, evidence = run(args.video, json.loads(args.timeline.read_text()))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for path, data in ((args.out, result), (args.evidence, evidence)):
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
