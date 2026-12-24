"""Read jersey numbers from machine-linked player tracks and raw video."""
import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
from contextlib import ExitStack
from dataclasses import dataclass
import importlib.util
import json
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory

import cv2
import numpy as np


@dataclass(frozen=True)
class Patch:
    frame: int
    box: tuple[int, int, int, int]
    method: str
    image: np.ndarray


def overlap(a, b):
    x1, y1, x2, y2 = a
    u1, v1, u2, v2 = b
    common = max(0, min(x2, u2) - max(x1, u1)) * max(0, min(y2, v2) - max(y1, v1))
    union = (x2 - x1) * (y2 - y1) + (u2 - u1) * (v2 - v1) - common
    return common / union if union > 0 else 0.


def actor_track(event, tracks):
    when = event.get("bbox_time", event.get("release_time", event["time"]))
    box = event.get("bbox")
    actor = event.get("actor")
    if isinstance(actor, dict):
        when = actor.get("time", actor.get("release_time", when))
        box = actor.get("bbox", box)
    track_id = event.get("track_id", actor.get("track_id") if isinstance(actor, dict) else None)
    eligible = []
    for group in tracks:
        if not group["interval"][0] <= when < group["interval"][1]:
            continue
        for track in group["tracks"]:
            if not track["observations"]:
                continue
            near = min(track["observations"], key=lambda o: abs(o["time"] - when))
            if abs(near["time"] - when) > .10:
                continue
            if track_id is not None and track["track_id"] != track_id:
                continue
            if box is not None:
                score = overlap(box, near["bbox"])
                if score >= .4:
                    eligible.append((score, group, track, bool(near.get("joints"))))
            elif track_id is not None:
                eligible.append((1., group, track, bool(near.get("joints"))))
    if "release_time" in event and any(row[3] for row in eligible):
        eligible = [row for row in eligible if row[3]]
    eligible.sort(key=lambda row: row[0], reverse=True)
    if not eligible or (len(eligible) > 1 and eligible[0][0] - eligible[1][0] < .12):
        return None
    _, group, track, _ = eligible[0]
    return group, track


def interpolate(observations, fps):
    """Sample original frames inside a continuous machine track fragment."""
    for left, right in zip(observations, observations[1:]):
        gap = right["time"] - left["time"]
        if not 0 < gap <= .14:
            continue
        for index in range(round(left["time"] * fps), round(right["time"] * fps)):
            fraction = min(1, max(0, (index / fps - left["time"]) / gap))
            yield index, tuple(round(a + (b - a) * fraction)
                               for a, b in zip(left["bbox"], right["bbox"]))


def crop_patch(frame, index, box, method, padding=.16):
    a, b, c, d = box
    dx, dy = (c - a) * padding, (d - b) * padding
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = max(0, round(a-dx)), max(0, round(b-dy)), min(w, round(c+dx)), min(h, round(d+dy))
    if min(x2 - x1, y2 - y1) < 8:
        return None
    return Patch(index, (x1, y1, x2, y2), method, frame[y1:y2, x1:x2].copy())


def fabric_patches(frame, index, box, team):
    """Propose white-on-blue or red-on-white lettering, allowing oblique digits."""
    x1, y1, x2, y2 = box
    w, h = x2-x1, y2-y1
    top, floor = y1 + round(h*.15), y1 + round(h*.66)
    hsv = cv2.cvtColor(frame[top:floor, x1:x2], cv2.COLOR_BGR2HSV)
    hue, sat, val = np.moveaxis(hsv, 2, 0)
    if team not in {"Blue", "White"}:
        return []
    if team == "Blue":
        pale = sat < 122
        detail = cv2.morphologyEx(val, cv2.MORPH_TOPHAT, np.ones((9, 9), dtype="uint8"))
        masks = [pale & (val > 133), pale & (val > 83) & (detail > 20)]
    else:
        red = (hue < 16) | (hue > 165)
        masks = [red & (sat > threshold) & (val > 56) for threshold in (90, 124)]
    proposals = []
    for mask in masks:
        _, _, components, _ = cv2.connectedComponentsWithStats(mask.astype("uint8"), 8)
        glyphs = [(int(a), int(b), int(c), int(d)) for a,b,c,d,size in components[1:]
                  if .045*h <= d <= .20*h and 2 <= c <= .56*w and size >= 10]
        for a,b,c,d in glyphs:
            if .38 <= c/d <= 1.65:
                proposals.append((1.3*d/h, (a+x1,b+top,a+c+x1,b+d+top)))
            for u,v,s,t in glyphs:
                if u <= a or not -.15*min(c,s) <= u-a-c <= .52*max(d,t):
                    continue
                if .48 <= d/t <= 2.05 and abs((b+d*.5)-(v+t*.5)) <= .62*max(d,t):
                    height = max(b+d, v+t)-min(b,v)
                    width = max(a+c, u+s)-a
                    if .40*height <= width <= 1.85*height:
                        quality = (d+t) / h - abs(d-t) / h
                        proposals.append((quality, (a+x1, min(b,v)+top, max(a+c,u+s)+x1, max(b+d,v+t)+top)))
    proposals.sort(reverse=True)
    kept = []
    for _, proposal in proposals:
        if any(overlap(proposal, prev.box) >= .54 for prev in kept):
            continue
        patch = crop_patch(frame, index, proposal, "fabric")
        if patch:
            kept.append(patch)
        if len(kept) >= 10:
            break
    return kept


def number_patches(detector, frame, index, box, whole_frame=False):
    """Apply a number detector on an enlarged player crop to keep tiny digits legible."""
    x1,y1,x2,y2 = box
    w,h = x2-x1,y2-y1
    if min(w,h) < 14:
        return []
    crop = frame if whole_frame else frame[y1:y2, x1:x2]
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    detection = detector.predict(rgb, threshold=.16)
    patches = []
    boxes = zip(detection.xyxy, detection.data["class_name"], detection.confidence)
    for (a,b,c,d),label,_ in sorted(boxes, key=lambda row: row[2], reverse=True):
        if label != "number":
            continue
        if whole_frame:
            a, b, c, d = a-x1, b-y1, c-x1, d-y1
        mid = ((a+c)*.5/w, (b+d)*.5/h)
        if not (.02<=mid[0]<=.98 and .16<=mid[1]<=.67 and .038*h<=d-b<=.24*h):
            continue
        proposal = (a+x1,b+y1,c+x1,d+y1)
        if any(overlap(proposal,p.box) >= .45 for p in patches):
            continue
        patch=crop_patch(frame,index,proposal,"number detector")
        if patch:
            patches.append(patch)
        if len(patches)>=3:
            break
    return patches


def pose_patches(pose, frame, index, box, device):
    """Rectify the shirt in the actor box using paired shoulder and hip landmarks."""
    x1, y1, x2, y2 = box
    actor = frame[y1:y2, x1:x2]
    h, w = actor.shape[:2]
    if min(h,w) < 14:
        return []
    result = pose.predict(actor, imgsz=384, conf=.28, device=device, verbose=False)[0]
    if result.keypoints is None or result.keypoints.conf is None:
        return []
    xy = result.keypoints.xy.cpu().numpy()
    confidence = result.keypoints.conf.cpu().numpy()
    boxes = result.boxes.xyxy.cpu().numpy()
    eligible = []
    for coordinates, scores, predicted in zip(xy, confidence, boxes):
        if min(scores[[5,6,11,12]]) < .34 or overlap(predicted, (0,0,w,h)) < .42:
            continue
        shoulders = sorted(coordinates[[5, 6]], key=lambda p:p[0])
        hips = sorted(coordinates[[11, 12]], key=lambda p:p[0])
        shoulder_width = float(np.linalg.norm(shoulders[1]-shoulders[0]))
        hip_width = float(np.linalg.norm(hips[1]-hips[0]))
        torso_height = float(np.linalg.norm(np.mean(shoulders,axis=0)-np.mean(hips,axis=0)))
        if min(shoulder_width, hip_width) < 10 or not .18*h<=torso_height<=.62*h:
            continue
        eligible.append((float(np.mean(scores[[5,6,11,12]])), shoulders, hips))
    eligible.sort(key=lambda v:v[0],reverse=True)
    if not eligible or (len(eligible)>1 and eligible[0][0]-eligible[1][0]<.12):
        return []
    _, shoulders, hips = eligible[0]
    shoulders = [point + (x1, y1) for point in shoulders]
    hips = [point + (x1, y1) for point in hips]
    return rectify_torso(frame, index, box, shoulders, hips)


def rectify_torso(frame, index, box, shoulders, hips):
    patches = []
    for upper, lower in ((.17,.80),(.32,.86),(.38,.72)):
        top = [s + upper * (p-s) for s,p in zip(shoulders, hips)]
        bottom = [s + lower * (p-s) for s,p in zip(shoulders, hips)]
        for edge in (top, bottom):
            side=edge[1]-edge[0]
            edge[0] -= .10*side
            edge[1] += .10*side
        points=np.float32([*top,*bottom])
        target=np.float32([[0,0],[95,0],[0,63],[95,63]])
        rectified = cv2.warpPerspective(frame, cv2.getPerspectiveTransform(points,target),(96,64))
        patches.append(Patch(index,box,"pose torso",rectified))
        for a,b in ((.02,.58),(.19,.77),(.41,.98)):
            crop = rectified[round(64*a):round(64*b),8:88]
            patches.append(Patch(index,box,"pose band",crop))
    return patches


def load_parseq(reader_path, device, checkpoint):
    from torchvision import transforms

    import sys
    # The checkout keeps research weights and their upstream inference adapter together.
    sys.path.insert(0, str(reader_path))
    spec = importlib.util.spec_from_file_location("local_actor_parseq", reader_path / "parseq_probe.py")
    reader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reader)
    ckpt = reader.load_checkpoint(reader_path / f"{checkpoint}.ckpt")
    params = ckpt["hyper_parameters"]
    model = reader.PARSeq(**params)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model = model.eval().to(device)
    transform = transforms.Compose([transforms.Resize(params["img_size"], transforms.InterpolationMode.BICUBIC),
                                    transforms.ToTensor(), transforms.Normalize(.5,.5)])
    return model, transform


def read_patches(patches, reader_path, device, checkpoint, loaded=None, rotation_degrees=(-22, 22)):
    import torch
    from PIL import Image

    model, transform = loaded if loaded is not None else load_parseq(reader_path, device, checkpoint)
    variants = []
    for index, patch in enumerate(patches):
        color_conversion = cv2.COLOR_GRAY2RGB if patch.image.ndim == 2 else cv2.COLOR_BGR2RGB
        image = cv2.cvtColor(patch.image, color_conversion)
        variants.append((index, "native", transform(Image.fromarray(image))))
        for degree in rotation_degrees:
            h,w = image.shape[:2]
            affine = cv2.getRotationMatrix2D((w/2,h/2), degree, 1)
            front = cv2.warpAffine(image, affine, (w,h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            variants.append((index, str(degree), transform(Image.fromarray(front))))
    reads = []
    with torch.inference_mode():
        for start in range(0,len(variants),40):
            chunk=variants[start:start+40]
            scores=model(torch.stack([row[2] for row in chunk]).to(device)).softmax(-1).cpu()
            numbers, confidences=model.tokenizer.decode(scores)
            reads.extend({"patch": index, "rotation": rotation, "number": number, "confidence": float(confidence.prod())}
                         for (index,rotation,_),number,confidence in zip(chunk,numbers,confidences))
    return reads


def choose_jersey(patches, readings, fps, pose_only=False):
    # Collapse rotation/crop variants within a frame, and discard ambiguous readings.
    votes = defaultdict(dict)
    for row in readings:
        if not re.fullmatch(r"[0-9]{1,2}", row["number"]) or row["confidence"] < .58:
            continue
        patch=patches[row["patch"]]
        is_pose=patch.method.startswith("pose")
        if is_pose != pose_only:
            continue
        score=row["confidence"] * (1 if is_pose or patch.method=="number detector" else .9)
        frame=votes[patch.frame]
        if score > frame.get(row["number"], (0,None))[0]:
            frame[row["number"]]=(score,patch)
    tally=Counter()
    frames=defaultdict(list)
    detector_frames=Counter()
    for frame, candidates in votes.items():
        viable=sorted(candidates.items(), key=lambda item:item[1][0], reverse=True)
        number,(score,patch)=viable[0]
        if len(viable)>1 and score-viable[1][1][0]<.07:
            continue
        tally[number]+=score
        frames[number].append(frame)
        detector_frames[number]+=patch.method=="number detector" or patch.method.startswith("pose")
    evidence = [{"number":number,"weight":round(weight,3),"frames":len(frames[number]),
                 "detector_frames":detector_frames[number]} for number,weight in tally.most_common(8)]
    if evidence:
        best=evidence[0]["number"]
        if (len(frames[best])>=3 and (max(frames[best])-min(frames[best]))/fps>=.16
                and tally[best]/tally.total()>=.63 and detector_frames[best]>=2):
            return best,evidence
    return None,evidence


def vision_patches(frame, index, box, team, joints=None, contact_local=False, contact_fabric=False):
    x1, y1, x2, y2 = box
    width, height = x2 - x1, y2 - y1
    if min(width, height) < 14:
        return []
    torso = crop_patch(frame, index, (x1 + .12 * width, y1 + .19 * height,
                                     x2 - .12 * width, y1 + .62 * height), "vision torso", 0)
    color_crops = fabric_patches(frame, index, box, team)[:6] if not contact_local or contact_fabric else []
    candidates = ([torso] if torso is not None else []) + color_crops
    if joints and len(joints) >= 13:
        landmarks = np.asarray([joints[idx] for idx in (5, 6, 11, 12)])
        if landmarks.shape == (4, 3) and np.min(landmarks[:, 2]) >= .45:
            shoulders = sorted(landmarks[:2, :2], key=lambda point: point[0])
            hips = sorted(landmarks[2:, :2], key=lambda point: point[0])
            shirt_height = np.linalg.norm(np.mean(shoulders, axis=0) - np.mean(hips, axis=0))
            if .18 * height <= shirt_height <= .62 * height and min(np.linalg.norm(edge[1] - edge[0])
                    for edge in (shoulders, hips)) >= 10:
                torso_crops = rectify_torso(frame, index, box, shoulders, hips)
                if contact_local:
                    # Use observed shoulder and hip positions for the contact torso crops.
                    candidates = [Patch(index, box, "vision torso", patch.image)
                                  for patch in torso_crops[:8]] + color_crops
                else:
                    candidates.append(Patch(index, box, "vision torso", torso_crops[0].image))
    patches = []
    for candidate in candidates:
        gray = cv2.cvtColor(candidate.image, cv2.COLOR_BGR2GRAY)
        patches.append(Patch(index, candidate.box, candidate.method, vision_image(gray)))
        if (candidate.method == "fabric" or contact_local) and team in {"Blue", "White"}:
            blue, green, red = np.moveaxis(candidate.image.astype(np.float32), 2, 0)
            if team == "White":
                strength = red - .5 * (blue + green)
            else:
                # Favor pale numbers over the surrounding saturated blue fabric.
                strength = .65 * red + .35 * green - .32 * blue
            low, high = np.percentile(strength, [8, 96])
            if high - low >= 28:
                contrast = np.uint8(255 * (1 - np.clip((strength - low) / (high - low), 0, 1)))
                method = "vision torso" if candidate.method == "vision torso" else "fabric contrast"
                patches.append(Patch(index, candidate.box, method, vision_image(contrast)))
    return patches


def vision_image(gray):
    scale = max(1., min(6., 180. / max(gray.shape)))
    gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
    border = int(np.median(np.concatenate((gray[0], gray[-1], gray[:, 0], gray[:, -1]))))
    return cv2.copyMakeBorder(gray, 9, 9, 9, 9, cv2.BORDER_CONSTANT, value=border)


def track_frames(capture, track, fps, limit, include_near_pose=False):
    max_index = round(capture.get(cv2.CAP_PROP_FRAME_COUNT)) - 1
    frames = dict(interpolate(track["observations"], fps))
    landmarks = {}
    for observation in track["observations"]:
        index = round(observation["time"] * fps)
        frames[index] = tuple(round(x) for x in observation["bbox"])
        landmarks[index] = observation.get("joints")
    indices = [idx for idx in sorted(frames) if 0 <= idx <= max_index]
    pose_frames = sorted(index for index, joints in landmarks.items() if joints)
    if len(indices) > limit:
        keep = np.linspace(0, len(indices) - 1, limit).round().astype(int)
        indices = [indices[position] for position in keep]
    last = -10
    for index in indices:
        if index - last > 4:
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        else:
            for _ in range(index - last - 1):
                capture.grab()
        ok, frame = capture.read()
        last = index
        if not ok:
            continue
        height, width = frame.shape[:2]
        x1, y1, x2, y2 = frames[index]
        box = (max(0, x1), max(0, y1), min(width, x2), min(height, y2))
        if min(box[2] - box[0], box[3] - box[1]) >= 14:
            joints = landmarks.get(index)
            if include_near_pose and not joints and pose_frames:
                position = bisect_left(pose_frames, index)
                nearest = min(pose_frames[max(position - 1, 0):position + 1], key=lambda value: abs(value - index))
                if abs(nearest - index) / fps <= .040:
                    joints = landmarks[nearest]
            yield index, frame, box, joints


def collect_vision(capture, track, team, fps, contact_local=False, contact_fabric=False):
    return [patch for index, frame, box, joints in track_frames(capture, track, fps, 48, contact_local)
            for patch in vision_patches(frame, index, box, team, joints, contact_local, contact_fabric)]


def compile_vision(directory):
    swift = shutil.which("swiftc")
    if not swift:
        raise RuntimeError("The vision jersey reader requires macOS Swift and Apple Vision.")
    folder = Path(directory)
    executable = folder / "jersey-vision"
    completed = subprocess.run([swift, "-module-cache-path", str(folder / "swift-cache"),
                                str(Path(__file__).with_name("jersey_vision.swift")), "-o", str(executable)],
                               capture_output=True, text=True, timeout=120, check=False)
    if completed.returncode:
        raise RuntimeError(f"Vision jersey reader could not compile: {completed.stderr.strip()}")
    return executable


def read_vision(patches, executable):
    with TemporaryDirectory(prefix="courtvision-jersey-") as directory:
        folder = Path(directory)
        paths = []
        for index, patch in enumerate(patches):
            path = folder / f"{index}.png"
            if not cv2.imwrite(str(path), patch.image):
                raise OSError(f"Unable to save jersey patch {path}")
            paths.append(str(path))
        manifest = folder / "patches.json"
        manifest.write_text(json.dumps(paths), encoding="utf-8")
        completed = subprocess.run([str(executable), str(manifest)],
                                   capture_output=True, text=True, timeout=240, check=False)
        if completed.returncode:
            raise RuntimeError(f"Vision jersey reader failed: {completed.stderr.strip()}")
        return json.loads(completed.stdout)


def choose_vision_jersey(patches, readings, fps):
    votes = defaultdict(dict)
    for row in readings:
        patch = patches[row["patch"]]
        number, confidence = row["number"], row["confidence"]
        if not re.fullmatch(r"[0-9]{1,2}", number) or confidence < .55:
            continue
        score = confidence * (1. if patch.method == "vision torso" else .83)
        candidates = votes[patch.frame]
        if score > candidates.get(number, (0., None))[0]:
            candidates[number] = (score, patch.method)
    tally = Counter()
    frames = defaultdict(list)
    torso_frames = Counter()
    for frame, choices in votes.items():
        ranked = sorted(choices.items(), key=lambda item: item[1][0], reverse=True)
        number, (score, method) = ranked[0]
        if len(ranked) > 1 and score - ranked[1][1][0] < .09:
            continue
        tally[number] += score
        frames[number].append(frame)
        torso_frames[number] += method == "vision torso"
    evidence = [{"number": number, "weight": round(score, 3), "frames": len(frames[number]),
                 "torso_frames": torso_frames[number]} for number, score in tally.most_common(8)]
    resolved = None
    if evidence:
        best = evidence[0]["number"]
        share = tally[best] / tally.total()
        if len(frames[best]) >= 3 and (max(frames[best]) - min(frames[best])) / fps >= .16 and share >= .70:
            resolved = best
    return resolved, evidence


def collect(capture, track, team, detector, fps, pose=None, device="cpu", contact_local=False):
    patches = []
    for index, frame, box, joints in track_frames(capture, track, fps, 48, contact_local):
        if detector is not None:
            patches.extend(number_patches(detector,frame,index,box))
            patches.extend(number_patches(detector,frame,index,box,whole_frame=True))
        if not contact_local:
            patches.extend(fabric_patches(frame,index,box,team))
        if joints and len(joints) >= 13:
            shoulders, hips = ([joints[i] for i in indices] for indices in ((5,6),(11,12)))
            if min(j[-1] for j in shoulders + hips) >= .34:
                shoulders, hips = (sorted((np.float32(j[:2]) for j in group),key=lambda p:p[0])
                                    for group in (shoulders, hips))
                patches.extend(rectify_torso(frame,index,box,shoulders,hips))
        elif pose is not None and index % 2 == 0:
            patches.extend(pose_patches(pose,frame,index,box,device))
    return patches


def contact_track(event, track):
    """Use an actor's jersey close to the first controlled touch."""
    when = event.get("bbox_time", event["time"])
    observations = [row for row in track["observations"] if when - .24 <= row["time"] <= when + .24]
    return {**track, "observations": observations}


def enrich_timeline(event_data, records):
    identities = defaultdict(set)
    for event in (*records, *event_data.get("controls", [])):
        if event.get("jersey_track") is not None:
            identities[event["jersey_track"]].add((event.get("team"), event["player"]))
    resolved = {track_id: next(iter(values)) for track_id, values in identities.items() if len(values) == 1}
    timeline = {**event_data, "events": records}
    timeline["jersey_identities"] = [
        {"track_id": track_id, "team": team, "player": player}
        for track_id, (team, player) in resolved.items() if player is not None
    ]
    for name in ("phases", "controls"):
        if name in event_data:
            timeline[name] = [
                {**row, "player": resolved[row["track_id"]][1]}
                if row.get("track_id") in resolved and resolved[row["track_id"]][1] is not None
                and row.get("team") == resolved[row["track_id"]][0] else row
                for row in event_data[name]
            ]
    return timeline


def strong_vote(evidence):
    if evidence:
        leader = evidence[0]
        weight = sum(row["weight"] for row in evidence)
        if leader["frames"] >= 6 and leader["weight"] >= .72 * weight:
            return leader["number"]
    return None


def combine_parseq_votes(number, pose_number, evidence):
    if number and pose_number and number != pose_number:
        return None
    if not number and pose_number and evidence:
        # A high-consensus conflicting reading can veto a pose prediction even
        # when the color crop lacks detector evidence to assign the jersey alone.
        leader = strong_vote(evidence)
        if leader is not None and leader != pose_number:
            return None
    return number or pose_number


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video",type=Path)
    parser.add_argument("events",type=Path)
    parser.add_argument("tracks",type=Path,nargs="*",help="Machine player track files. Defaults to embedded track_sets.")
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--backend",choices=("parseq","vision"),default="parseq",
                        help="Use local model weights or macOS Vision without third-party weights.")
    parser.add_argument("--detector",type=Path,help="Optional local number detector for PARSeq. Without it use jersey color and pose crops.")
    parser.add_argument("--reader-path",type=Path,help="Directory containing local PARSeq code and checkpoint.")
    parser.add_argument("--checkpoint",default="soccer",choices=["soccer","hockey"])
    parser.add_argument("--device",default="mps")
    parser.add_argument("--patches-out",type=Path,help="Optional directory of candidate number crops.")
    parser.add_argument("--pose",type=Path,help="Local pose checkpoint for torso rectification.")
    parser.add_argument("--contact-local",action="store_true",help="Read rebound and control jerseys near the first touch.")
    parser.add_argument("--contact-fabric",action="store_true",help="Include jersey-color crops in the local Vision contact window.")
    args=parser.parse_args()
    if args.contact_fabric and (not args.contact_local or args.backend != "vision"):
        parser.error("--contact-fabric requires --backend vision and --contact-local.")

    event_data=json.loads(args.events.read_text())
    if event_data.get("source")!="automatic":
        raise ValueError("Actor number recognition requires automatically produced events.")
    tracks=[json.loads(p.read_text()) for p in args.tracks] if args.tracks else event_data.get("track_sets", [])
    if not isinstance(tracks, list):
        raise ValueError("Machine track_sets must be a list of groups.")
    if any(g["video"]!=args.video.name or any(t.get("number_anchor") or t.get("number_source")=="manual_anchor"
                                            for t in g["tracks"]) for g in tracks):
        raise ValueError("Use matching video and raw machine player tracks with no manual number anchors.")
    if event_data.get("video", args.video.name) != args.video.name:
        raise ValueError("The automatic events refer to another video.")
    detector=None
    pose=None
    if args.backend == "parseq":
        if not args.reader_path:
            parser.error("The parseq backend requires --reader-path.")
        if args.detector:
            from rfdetr import RFDETRNano
            detector=RFDETRNano(pretrain_weights=str(args.detector),num_classes=5,device=args.device)
        if args.pose:
            from ultralytics import YOLO

            pose=YOLO(str(args.pose))
    capture=cv2.VideoCapture(str(args.video))
    fps=capture.get(cv2.CAP_PROP_FPS)
    if not capture.isOpened() or fps<=0:
        raise ValueError("Cannot read source video.")
    records=[]
    resolved_tracks={}
    resources=ExitStack()
    vision_reader=None
    parseq_reader=None
    try:
        for event in (*event_data["events"], *event_data.get("controls", [])):
            match=actor_track(event,tracks)
            event={**event,"player":None}
            if match:
                group,track=match
                team=event.get("team") or track.get("team")
                contact_local = args.contact_local and event.get("kind") in {"rebound", "control"}
                contact_time = event.get("bbox_time", event["time"]) if contact_local else None
                track_key = (id(group), track["track_id"], team, contact_time)
                if track_key not in resolved_tracks:
                    read_track = contact_track(event, track) if contact_local else track
                    pose_evidence=[]
                    reader=args.checkpoint
                    if args.backend == "vision":
                        patches=collect_vision(capture,read_track,team,fps,contact_local,args.contact_fabric)
                        if patches and vision_reader is None:
                            vision_reader=compile_vision(resources.enter_context(TemporaryDirectory(prefix="courtvision-vision-")))
                        reads=read_vision(patches,vision_reader) if patches else []
                        number,evidence=choose_vision_jersey(patches,reads,fps)
                        reader="apple-vision"
                    else:
                        patches=collect(capture,read_track,team,detector,fps,pose,args.device,contact_local)
                        if patches and parseq_reader is None:
                            parseq_reader=load_parseq(args.reader_path,args.device,args.checkpoint)
                        reads=read_patches(patches,args.reader_path,args.device,args.checkpoint,parseq_reader) if patches else []
                        number,evidence=choose_jersey(patches,reads,fps)
                        pose_number,pose_evidence=choose_jersey(patches,reads,fps,pose_only=True)
                        number=combine_parseq_votes(number,pose_number,evidence)
                    if args.patches_out:
                        folder = args.patches_out / str(track["track_id"])
                        folder.mkdir(parents=True, exist_ok=True)
                        crop_manifest = []
                        for index, patch in enumerate(patches):
                            name = f"{patch.frame:06}-{index:04}-{patch.method.replace(' ', '-')}.png"
                            if not cv2.imwrite(str(folder / name), patch.image):
                                raise OSError(f"Unable to save jersey crop {folder / name}")
                            crop_manifest.append({"patch": index, "file": name, "frame": patch.frame,
                                                  "time": round(patch.frame / fps, 6), "bbox": patch.box,
                                                  "method": patch.method})
                        (folder / "manifest.json").write_text(json.dumps(crop_manifest,indent=2)+"\n")
                        (folder / "readings.json").write_text(json.dumps(reads,indent=2)+"\n")
                    resolved_tracks[track_key]=(number,evidence,pose_evidence,len(patches),reader)
                number,evidence,pose_evidence,patch_count,reader=resolved_tracks[track_key]
                event.update(player=number, jersey_number_source="automatic" if number else "unresolved",
                             jersey_evidence=evidence, pose_number_evidence=pose_evidence,
                             jersey_patches=patch_count,
                             jersey_track=track["track_id"], reader=reader)
                print(event["time"],event["jersey_track"],patch_count,number,evidence,pose_evidence,flush=True)
            else:
                event["jersey_number_source"]="no unambiguous player track"
            records.append(event)
    finally:
        capture.release()
        resources.close()
    event_count = len(event_data["events"])
    if "controls" in event_data:
        event_data = {**event_data, "controls": records[event_count:]}
    result=enrich_timeline(event_data,records[:event_count])
    args.out.write_text(json.dumps({**result,"source":"automatic","video":args.video.name},indent=2)+"\n")


if __name__=="__main__":
    main()
