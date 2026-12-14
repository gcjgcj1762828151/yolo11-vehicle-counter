"""Verification diagnostics for line-crossing counting.

Re-runs tracking on a video and checks:
1. Every counting event is backed by a genuine trajectory crossing the line.
2. Possible *missed* counts: a track disappears near the line and a new track
   appears on the opposite side shortly after, continuing the same motion
   (typical ByteTrack ID-switch failure mode).
3. Possible *double* counts: two events in a short time window and nearly the
   same position (two IDs on one vehicle).

Usage:
    python scripts/diagnose_tracking.py --video assets/highway_spring.mp4 \
        --model models/yolo11n.pt --out results/diagnostics_spring.json
"""

import argparse
import json
import os
import sys
from collections import defaultdict

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vehicle_counter import VehicleCounterPipeline, default_line_for
from vehicle_counter.counter import LineCounter
from vehicle_counter.geometry import signed_distance
from vehicle_counter.utils import ascii_io_path, resolve_project_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="assets/highway_spring.mp4")
    ap.add_argument("--model", default="models/yolo11n.pt")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--line-y", type=float, default=None)
    ap.add_argument("--out", default="results/diagnostics.json")
    args = ap.parse_args()

    video_path = resolve_project_path(args.video)
    line = default_line_for(video_path.name)
    if args.line_y is not None:
        line.p1 = (line.p1[0], args.line_y)
        line.p2 = (line.p2[0], args.line_y)

    pipe = VehicleCounterPipeline(model_path=args.model, conf=args.conf, line=line)
    pipe.warmup()
    pipe.model.reset_callbacks()
    pipe.model.predictor = None
    names = pipe.model.names if isinstance(pipe.model.names, dict) else dict(enumerate(pipe.model.names))
    counter = LineCounter(line=line, hysteresis_px=pipe.hysteresis_px, min_hits=pipe.min_hits)

    tracks = defaultdict(list)  # tid -> [(frame, t, x, y, w, h, cls, conf)]
    frame_size = None

    with ascii_io_path(video_path) as (p, _):
        cap = cv2.VideoCapture(str(p))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_size is None:
                frame_size = frame.shape[:2]
            res = pipe.model.track(
                frame, persist=True, conf=pipe.conf, iou=pipe.iou, imgsz=pipe.imgsz,
                classes=list(pipe.classes), tracker=pipe.tracker, device=pipe.device, verbose=False,
            )[0]
            dets = pipe._parse_detections(res, names)
            for d in dets:
                x1, y1, x2, y2 = d["box"]
                tracks[d["track_id"]].append(
                    (idx, idx / fps, (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1, d["cls_name"], d["conf"])
                )
            counter.update(dets, idx, idx / fps, frame.shape)
            idx += 1
        cap.release()

    H, W = frame_size
    a = (line.p1[0] * W, line.p1[1] * H)
    b = (line.p2[0] * W, line.p2[1] * H)

    # ---- 1. verify each event against its own trajectory ----------------
    # The event fires on the frame where the anchor is already beyond the
    # hysteresis band on the new side; the previous frame(s) must be beyond
    # the band on the old side.
    verified = []
    for ev in counter.events:
        tr = tracks[ev.track_id]
        by_frame = {r[0]: r for r in tr}
        old_side = 1 if ev.direction == "pos_to_neg" else -1
        new_side = -old_side
        # last observation firmly on the old side (beyond hysteresis) before
        # the event frame, and first observation firmly on the new side at or
        # after the event frame.
        h = pipe.hysteresis_px
        prev_rec = None
        for r in reversed([r for r in tr if r[0] < ev.frame]):
            if signed_distance(a, b, (r[2], r[3])) * old_side > h:
                prev_rec = r
                break
        cur_rec = None
        for r in tr:
            if r[0] >= ev.frame and signed_distance(a, b, (r[2], r[3])) * new_side > h:
                cur_rec = r
                break
        d_before = signed_distance(a, b, (prev_rec[2], prev_rec[3])) if prev_rec else None
        d_after = signed_distance(a, b, (cur_rec[2], cur_rec[3])) if cur_rec else None
        ok = (
            d_before is not None
            and d_after is not None
            and d_before * old_side > h
            and d_after * new_side > h
            and (cur_rec[0] - prev_rec[0]) <= 20
        )
        verified.append({
            "time_s": round(ev.time, 3),
            "frame": ev.frame,
            "track_id": ev.track_id,
            "class": ev.cls_name,
            "direction": ev.direction,
            "x_norm": round(ev.point[0], 3),
            "signed_dist_before_px": round(float(d_before), 1) if d_before is not None else None,
            "signed_dist_after_px": round(float(d_after), 1) if d_after is not None else None,
            "backed_by_trajectory": bool(ok),
        })

    # ---- 1b. side flips that were NOT counted (suppressed) ---------------
    suppressed = []
    for tid, tr in tracks.items():
        if len(tr) < 2:
            continue
        prev = None
        for r in tr:
            d = signed_distance(a, b, (r[2], r[3]))
            side = 1 if d > pipe.hysteresis_px else (-1 if d < -pipe.hysteresis_px else 0)
            if side != 0 and prev is not None and side != prev and len(tr) >= 2:
                # Was an event recorded for this tid near this frame?
                counted = any(
                    e.track_id == tid and abs(e.frame - r[0]) <= 2 for e in counter.events
                )
                if not counted and len([x for x in tr if x[0] <= r[0]]) >= pipe.min_hits:
                    suppressed.append({
                        "track_id": tid, "frame": r[0], "time_s": round(r[1], 3),
                        "x_norm": round(r[2] / W, 3), "cls": r[6], "hits": len(tr),
                    })
            if side != 0:
                prev = side

    # ---- 2. missed-crossing candidates via ID-switch heuristic -----------
    firsts, lasts = {}, {}
    for tid, tr in tracks.items():
        if tr:
            firsts[tid] = tr[0]
            lasts[tid] = tr[-1]

    def signed_side(x, y):
        return np.sign(signed_distance(a, b, (x, y)))

    missed_candidates = []
    ended_near = []  # (tid, last) where last point is within 60px of line
    for tid, last in lasts.items():
        d = abs(signed_distance(a, b, (last[2], last[3])))
        if d < 60:
            ended_near.append((tid, last))
    born_near = []
    for tid, first in firsts.items():
        d = abs(signed_distance(a, b, (first[2], first[3])))
        if d < 60:
            born_near.append((tid, first))

    for ta, la in ended_near:
        for tb, fb in born_near:
            if ta == tb:
                continue
            gap = fb[0] - la[0]
            if not (0 < gap <= 20):
                continue
            side_a = signed_side(la[2], la[3])
            side_b = signed_side(fb[2], fb[3])
            if side_a == 0 or side_b == 0 or side_a == side_b:
                continue
            dist = float(np.hypot(fb[2] - la[2], fb[3] - la[3]))
            if dist > 90:
                continue
            # velocity continuity
            tr_a = tracks[ta]
            if len(tr_a) < 2:
                continue
            va = (la[2] - tr_a[-2][2], la[3] - tr_a[-2][3])
            tr_b = tracks[tb]
            if len(tr_b) < 2:
                continue
            vb = (tr_b[1][2] - fb[2], tr_b[1][3] - fb[3])
            na, nb = np.hypot(*va), np.hypot(*vb)
            if na < 1 or nb < 1:
                continue
            cos = (va[0] * vb[0] + va[1] * vb[1]) / (na * nb)
            if cos > 0.5:
                missed_candidates.append({
                    "old_track": int(ta), "old_last_frame": int(la[0]), "old_last_t": round(la[1], 2),
                    "new_track": int(tb), "new_first_frame": int(fb[0]), "new_first_t": round(fb[1], 2),
                    "gap_frames": int(gap), "dist_px": round(dist, 1),
                    "x_norm": round(fb[2] / W, 3), "cls_old": la[6], "cls_new": fb[6],
                    "cos_sim": round(float(cos), 2),
                })

    # ---- 3. duplicate-count candidates -----------------------------------
    # Two counts on the *same physical vehicle* would come from an ID split:
    # track A (older) ends near the line, and a new track B is born right
    # there continuing the motion, with both A and B producing an event.
    # Two different cars following each other in the same lane are tracked
    # simultaneously (A is still alive below the line when B crosses), so
    # they are not flagged.
    events = sorted(counter.events, key=lambda e: e.time)
    duplicates = []
    for i in range(len(events)):
        for j in range(i + 1, len(events)):
            e1, e2 = events[i], events[j]
            if e1.track_id == e2.track_id or e1.direction != e2.direction:
                continue
            if e2.time - e1.time > 2.5:
                continue
            dx = abs(e1.point[0] - e2.point[0]) * W
            if dx >= 50:
                continue
            ta, tb = e1.track_id, e2.track_id
            last_a, first_b = lasts[ta], firsts[tb]
            gap = first_b[0] - last_a[0]
            dist = float(np.hypot(first_b[2] - last_a[2], first_b[3] - last_a[3]))
            # split signature: B is born shortly after/overlapping A's death, near A's last position
            is_split = (-5 <= gap <= 20) and dist < 90
            if is_split:
                duplicates.append({
                    "event_a": {"time_s": round(e1.time, 2), "track_id": ta, "x_norm": round(e1.point[0], 3), "class": e1.cls_name},
                    "event_b": {"time_s": round(e2.time, 2), "track_id": tb, "x_norm": round(e2.point[0], 3), "class": e2.cls_name},
                    "dx_px": round(float(dx), 1), "dt_s": round(e2.time - e1.time, 2),
                    "gap_frames": int(gap), "handover_dist_px": round(dist, 1),
                })

    out = {
        "video": video_path.name,
        "model": os.path.basename(args.model),
        "counts": counter.counts(),
        "num_events": len(verified),
        "events_verified_all": all(v["backed_by_trajectory"] for v in verified),
        "events": verified,
        "suppressed_side_flips": suppressed,
        "missed_candidates": missed_candidates,
        "duplicate_candidates": duplicates,
        "num_tracks": len(tracks),
    }
    outp = resolve_project_path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"events={len(verified)} all_backed={out['events_verified_all']}")
    print(f"suppressed={len(suppressed)} missed_candidates={len(missed_candidates)} duplicates={len(duplicates)}")
    for c in missed_candidates:
        print("  MISSED?", c)
    for c in duplicates:
        print("  DUP?", c)
    for s in suppressed[:10]:
        print("  SUPPRESSED", s)


def line_thresh(h):
    return h


if __name__ == "__main__":
    main()
