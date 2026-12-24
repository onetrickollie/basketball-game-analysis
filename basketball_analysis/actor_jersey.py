"""Read jersey numbers from machine-linked player tracks and raw video."""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import importlib.util
import json
from pathlib import Path
import re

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
    return common / ((x2 - x1) * (y2 - y1) + (u2 - u1) * (v2 - v1) - common)


def actor_track(event, tracks):
    when = event.get("release_time", event["time"])
    box = event.get("bbox")
    actor = event.get("actor")
    if isinstance(actor, dict):
        when = actor.get("time", actor.get("release_time", when))
        box = actor.get("bbox", box)
    track_id = event.get("track_id")
    eligible = []
    for group in tracks:
        if not group["interval"][0] <= when < group["interval"][1]:
            continue
        for track in group["tracks"]:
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


def read_patches(patches, reader_path, device, checkpoint):
    import torch
    from PIL import Image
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
    variants = []
    for index, patch in enumerate(patches):
        image = cv2.cvtColor(patch.image, cv2.COLOR_BGR2RGB)
        variants.append((index, "native", transform(Image.fromarray(image))))
        for degree in (-22, 22):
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


def collect(capture, track, team, detector, fps, pose=None, device="cpu"):
    patches = []
    for index, box in interpolate(track["observations"], fps):
        capture.set(cv2.CAP_PROP_POS_FRAMES,index)
        ok, frame=capture.read()
        if ok:
            patches.extend(number_patches(detector,frame,index,box))
            patches.extend(number_patches(detector,frame,index,box,whole_frame=True))
            patches.extend(fabric_patches(frame,index,box,team))
            if index % 2 == 0:
                nearest = min(track["observations"],key=lambda row: abs(row["time"] - index / fps))
                joints = nearest.get("joints")
                if joints and abs(nearest["time"] - index / fps) <= .025:
                    shoulders, hips = ([joints[i] for i in indices] for indices in ((5,6),(11,12)))
                    if min(j[-1] for j in shoulders + hips) >= .34:
                        shoulders, hips = (sorted((np.float32(j[:2]) for j in group),key=lambda p:p[0])
                                            for group in (shoulders, hips))
                        patches.extend(rectify_torso(frame,index,box,shoulders,hips))
                elif pose is not None:
                    patches.extend(pose_patches(pose,frame,index,box,device))
    return patches


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video",type=Path)
    parser.add_argument("events",type=Path)
    parser.add_argument("tracks",type=Path,nargs="+")
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--detector",type=Path,required=True)
    parser.add_argument("--reader-path",type=Path,required=True)
    parser.add_argument("--checkpoint",default="soccer",choices=["soccer","hockey"])
    parser.add_argument("--device",default="mps")
    parser.add_argument("--patches-out",type=Path,help="Optional directory of candidate number crops.")
    parser.add_argument("--pose",type=Path,help="Local pose checkpoint for torso rectification.")
    args=parser.parse_args()
    from rfdetr import RFDETRNano

    event_data=json.loads(args.events.read_text())
    if event_data.get("source")!="automatic":
        raise ValueError("Actor number recognition requires automatically produced events.")
    tracks=[json.loads(p.read_text()) for p in args.tracks]
    if any(g["video"]!=args.video.name or any(t.get("number_anchor") or t.get("number_source")=="manual_anchor"
                                            for t in g["tracks"]) for g in tracks):
        raise ValueError("Use matching video and raw machine player tracks with no manual number anchors.")
    detector=RFDETRNano(pretrain_weights=str(args.detector),num_classes=5,device=args.device)
    pose=None
    if args.pose:
        from ultralytics import YOLO

        pose=YOLO(str(args.pose))
    capture=cv2.VideoCapture(str(args.video))
    fps=capture.get(cv2.CAP_PROP_FPS)
    if not capture.isOpened() or fps<=0:
        raise ValueError("Cannot read source video.")
    records=[]
    try:
        for event in event_data["events"]:
            match=actor_track(event,tracks)
            event={**event,"player":None}
            if match:
                group,track=match
                team=event.get("team") or track.get("team")
                patches=collect(capture,track,team,detector,fps,pose,args.device)
                if args.patches_out:
                    folder = args.patches_out / str(track["track_id"])
                    folder.mkdir(parents=True, exist_ok=True)
                    for index, patch in enumerate(patches):
                        name = f"{patch.frame:06}-{index:04}-{patch.method.replace(' ', '-')}.png"
                        enlarged = cv2.resize(patch.image, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
                        cv2.imwrite(str(folder / name), enlarged)
                reads=read_patches(patches,args.reader_path,args.device,args.checkpoint) if patches else []
                number,evidence=choose_jersey(patches,reads,fps)
                pose_number,pose_evidence=choose_jersey(patches,reads,fps,pose_only=True)
                if pose_number and number is None:
                    number=pose_number
                elif pose_number and number!=pose_number:
                    number=None
                event.update(player=number, jersey_number_source="automatic" if number else "unresolved",
                             jersey_evidence=evidence, pose_number_evidence=pose_evidence,
                             jersey_patches=len(patches),
                             jersey_track=track["track_id"], reader=args.checkpoint)
                print(event["time"],event["jersey_track"],len(patches),number,evidence,pose_evidence,flush=True)
            else:
                event["jersey_number_source"]="no unambiguous player track"
            records.append(event)
    finally:
        capture.release()
    args.out.write_text(json.dumps({"source":"automatic","video":args.video.name,"events":records},indent=2)+"\n")


if __name__=="__main__":
    main()
