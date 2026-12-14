"""Reproducible experiment suite for the vehicle counter report.

Usage:
    python scripts/run_experiments.py all
    python scripts/run_experiments.py models
    python scripts/run_experiments.py methods
    python scripts/run_experiments.py ablation
    python scripts/run_experiments.py tracker
"""

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from typing import Dict, List, Optional

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ground_truth import GT_SPRING, gt_summary
from vehicle_counter import VehicleCounterPipeline, default_line_for
from vehicle_counter.counter import LineCounter, LineSpec
from vehicle_counter.utils import ascii_io_path, resolve_project_path

VIDEO = "assets/highway_spring.mp4"
RESULTS = resolve_project_path("results")
RESULTS.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------- #
# Evaluation helpers
# ---------------------------------------------------------------------- #
def match_events(gt: List[dict], pred: List[dict], dt_tol: float = 0.8, dx_tol: float = 0.06) -> dict:
    """Greedy one-to-one matching of predicted events to GT events (same direction)."""
    candidates = []
    for i, g in enumerate(gt):
        for j, p in enumerate(pred):
            if g["direction"] != p["direction"]:
                continue
            dt = abs(g["time_s"] - p["time_s"])
            dx = abs(g["x_norm"] - p["point_norm"][0])
            if dt <= dt_tol and dx <= dx_tol:
                candidates.append((dt / dt_tol + dx / dx_tol, i, j, dt, dx))
    candidates.sort()
    used_g, used_p = set(), set()
    matches, fps, fns = [], [], []
    for _, i, j, dt, dx in candidates:
        if i in used_g or j in used_p:
            continue
        used_g.add(i)
        used_p.add(j)
        matches.append({"gt_index": i, "pred_index": j, "dt_s": round(dt, 3), "dx": round(dx, 3),
                        "direction": gt[i]["direction"], "cls_gt": gt[i]["class"],
                        "cls_pred": pred[j]["class"]})
    for i in range(len(gt)):
        if i not in used_g:
            fns.append(gt[i])
    for j in range(len(pred)):
        if j not in used_p:
            fps.append({"time_s": round(pred[j]["time_s"], 3), "x_norm": round(pred[j]["point_norm"][0], 3),
                        "direction": pred[j]["direction"], "class": pred[j]["class"]})
    tp = len(matches)
    prec = tp / (tp + len(fps)) if (tp + len(fps)) else 0.0
    rec = tp / (tp + len(fns)) if (tp + len(fns)) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {
        "tp": tp, "fp": len(fps), "fn": len(fns),
        "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4),
        "false_positives": fps, "false_negatives": fns, "matches": matches,
    }


def counts_error(counts: dict, gt: dict) -> dict:
    out = {}
    for k in ("pos_to_neg", "neg_to_pos", "total"):
        out[f"abs_err_{k}"] = int(counts[k] - gt[k])
        out[f"rel_err_{k}_pct"] = round(100.0 * (counts[k] - gt[k]) / gt[k], 2) if gt[k] else 0.0
    return out


# ---------------------------------------------------------------------- #
# Tracking capture (for replaying the counter with different settings)
# ---------------------------------------------------------------------- #
def capture_tracks(model_path: str, conf: float = 0.25, iou: float = 0.5,
                   tracker: Optional[str] = None, video: str = VIDEO) -> dict:
    """Run detection+tracking once and record every frame's tracked boxes."""
    pipe = VehicleCounterPipeline(
        model_path=model_path, conf=conf, iou=iou, tracker=tracker or "configs/bytetrack_vehicle.yaml",
        line=default_line_for(video),
    )
    pipe.warmup()
    pipe.model.reset_callbacks()
    pipe.model.predictor = None
    names = pipe.model.names if isinstance(pipe.model.names, dict) else dict(enumerate(pipe.model.names))
    video_path = resolve_project_path(video)
    frames_dets = []
    frame_shape = None
    infer_times = []
    with ascii_io_path(video_path) as (p, _):
        cap = cv2.VideoCapture(str(p))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_shape is None:
                frame_shape = frame.shape
            t0 = time.perf_counter()
            res = pipe.model.track(
                frame, persist=True, conf=pipe.conf, iou=pipe.iou, imgsz=pipe.imgsz,
                classes=list(pipe.classes), tracker=pipe.tracker, device=pipe.device, verbose=False,
            )[0]
            infer_times.append(time.perf_counter() - t0)
            frames_dets.append(pipe._parse_detections(res, names))
            idx += 1
        cap.release()
    return {
        "frames_dets": frames_dets,
        "fps": fps,
        "frame_shape": frame_shape,
        "mean_track_ms": 1000.0 * float(np.mean(infer_times)),
    }


def replay_line_counter(captured: dict, line: LineSpec, hysteresis_px: float = 6.0,
                        min_hits: int = 3) -> dict:
    counter = LineCounter(line=line, hysteresis_px=hysteresis_px, min_hits=min_hits)
    fps = captured["fps"]
    for i, dets in enumerate(captured["frames_dets"]):
        counter.update(dets, i, i / fps, captured["frame_shape"])
    events = [e.to_dict() for e in sorted(counter.events, key=lambda e: e.time)]
    return {"counts": counter.counts(), "events": events, "counts_by_class": counter.counts_by_class()}


# ---------------------------------------------------------------------- #
# Experiment 1: detector model comparison
# ---------------------------------------------------------------------- #
def exp_models() -> pd.DataFrame:
    gt = gt_summary()
    rows = []
    for name in ("yolo11n.pt", "yolo11s.pt", "yolo11m.pt"):
        pipe = VehicleCounterPipeline(model_path=f"models/{name}", line=default_line_for(VIDEO))
        stats = pipe.process_video(VIDEO, draw=False, warmup=True)
        stats["_gt"] = gt
        stats_path = RESULTS / f"exp_model_{name.replace('.pt', '')}.json"
        stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

        m = match_events(GT_SPRING, stats["events"])
        counts = stats["counts"]
        row = {
            "model": name.replace(".pt", ""),
            "params_M": stats["meta"].get("params_m"),
            "weights_MB": stats["meta"].get("weights_mb"),
            "inference_ms": stats["meta"].get("inference_ms"),
            "track_call_ms": stats["meta"].get("track_call_ms"),
            "fps_infer_only": stats["meta"].get("fps_infer_only"),
            "peak_gpu_mb": stats["meta"].get("peak_gpu_mb"),
            "unique_ids": stats["unique_track_ids"],
            "count_up": counts["pos_to_neg"],
            "count_down": counts["neg_to_pos"],
            "count_total": counts["total"],
            "gt_total": gt["total"],
            "abs_err_total": counts["total"] - gt["total"],
            "rel_err_total_pct": round(100.0 * (counts["total"] - gt["total"]) / gt["total"], 2),
            "tp": m["tp"], "fp": m["fp"], "fn": m["fn"],
            "precision": m["precision"], "recall": m["recall"], "f1": m["f1"],
        }
        rows.append(row)
        print(f"[models] {row['model']}: total={row['count_total']} err={row['abs_err_total']:+d} "
              f"TP/FP/FN={m['tp']}/{m['fp']}/{m['fn']} fps={row['fps_infer_only']} gpu={row['peak_gpu_mb']}MB")
        (RESULTS / f"exp_model_{name.replace('.pt', '')}_matching.json").write_text(
            json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "exp_model_comparison.csv", index=False, encoding="utf-8-sig")
    (RESULTS / "exp_model_comparison.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return df


# ---------------------------------------------------------------------- #
# Experiment 2: counting method comparison
# ---------------------------------------------------------------------- #
def exp_methods() -> pd.DataFrame:
    gt = gt_summary()
    line = default_line_for(VIDEO)
    rows = []
    per_model = {}
    for name in ("yolo11n.pt", "yolo11s.pt", "yolo11m.pt"):
        cap = capture_tracks(f"models/{name}")
        frames_dets = cap["frames_dets"]
        H, W = cap["frame_shape"][:2]
        line_y_px = line.p1[1] * H
        band = 0.08 * H  # +/- 8% of frame height around the line
        x_lo, x_hi = line.p1[0] * W, line.p2[0] * W

        per_frame_counts = [len(d) for d in frames_dets]
        total_dets = int(sum(per_frame_counts))
        unique_ids = set()
        roi_ids_tight = set()
        roi_ids_band = set()
        for dets in frames_dets:
            for d in dets:
                tid = d["track_id"]
                unique_ids.add(tid)
                x1, y1, x2, y2 = d["box"]
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                if x_lo <= cx <= x_hi:
                    if abs(cy - line_y_px) < band:
                        roi_ids_band.add(tid)
                    if abs(cy - line_y_px) < 0.03 * H:
                        roi_ids_tight.add(tid)

        replay = replay_line_counter(cap, line)
        m_line = match_events(GT_SPRING, replay["events"])
        model_key = name.replace(".pt", "")
        per_model[model_key] = {
            "frame_total_detections": total_dets,
            "frame_mean_detections": round(float(np.mean(per_frame_counts)), 2),
            "frame_max_detections": int(np.max(per_frame_counts)),
            "unique_track_ids": len(unique_ids),
            "roi_id_dedup_band_8pct": len(roi_ids_band),
            "roi_id_dedup_band_3pct": len(roi_ids_tight),
            "line_crossing_total": replay["counts"]["total"],
            "line_crossing_up": replay["counts"]["pos_to_neg"],
            "line_crossing_down": replay["counts"]["neg_to_pos"],
            "line_match": {k: m_line[k] for k in ("tp", "fp", "fn", "precision", "recall", "f1")},
            "events": replay["events"],
        }
        for method, key, value in (
            ("M1 逐帧检测（平均每帧，辆/帧）", "frame_mean_detections", per_model[model_key]["frame_mean_detections"]),
            ("M2 跟踪ID去重（全画面独特ID数）", "unique_track_ids", len(unique_ids)),
            ("M3 跟踪ID过带去重（线附近±8%带内独特ID数）", "roi_id_dedup_band_8pct", len(roi_ids_band)),
            ("M4 越线计数（本文方法）", "line_crossing_total", replay["counts"]["total"]),
        ):
            is_flow = method.startswith("M4") or method.startswith("M3")
            rows.append({
                "model": model_key,
                "method": method,
                "value": value,
                "unit": "辆/帧" if method.startswith("M1") else "辆",
                "gt_total": gt["total"],
                "error_vs_gt": (value - gt["total"]) if not method.startswith("M1") else None,
                "rel_error_pct": round(100.0 * (value - gt["total"]) / gt["total"], 2) if not method.startswith("M1") else None,
                "flow_metric": is_flow,
            })
        print(f"[methods] {model_key}: mean/frame={per_model[model_key]['frame_mean_detections']}, "
              f"unique={len(unique_ids)}, band_ids={len(roi_ids_band)}, line={replay['counts']['total']} "
              f"TP/FP/FN={m_line['tp']}/{m_line['fp']}/{m_line['fn']}")
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "exp_method_comparison.csv", index=False, encoding="utf-8-sig")
    (RESULTS / "exp_method_comparison.json").write_text(
        json.dumps({"gt": gt, "models": per_model}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return df


# ---------------------------------------------------------------------- #
# Experiment 3: ablation (hysteresis, line position, confidence)
# ---------------------------------------------------------------------- #
def exp_ablation() -> dict:
    gt = gt_summary()
    line = default_line_for(VIDEO)
    out = {"gt": gt, "hysteresis": [], "line_position": [], "confidence": []}

    # ---- hysteresis + line position on cached tracks of yolo11n & yolo11m ----
    captured = {}
    for name in ("yolo11n.pt", "yolo11m.pt"):
        captured[name] = capture_tracks(f"models/{name}")

    for name, cap in captured.items():
        model_key = name.replace(".pt", "")
        for hyst in (0.0, 2.0, 6.0, 12.0, 24.0):
            rep = replay_line_counter(cap, line, hysteresis_px=hyst, min_hits=3)
            m = match_events(GT_SPRING, rep["events"])
            out["hysteresis"].append({
                "model": model_key, "hysteresis_px": hyst,
                "count_up": rep["counts"]["pos_to_neg"], "count_down": rep["counts"]["neg_to_pos"],
                "count_total": rep["counts"]["total"], "abs_err_total": rep["counts"]["total"] - gt["total"],
                "tp": m["tp"], "fp": m["fp"], "fn": m["fn"], "f1": m["f1"],
            })
        for ly in (0.35, 0.45, 0.55, 0.62, 0.70, 0.80):
            lspec = LineSpec((line.p1[0], ly), (line.p2[0], ly), line.label_pos_to_neg, line.label_neg_to_pos)
            rep = replay_line_counter(cap, lspec, hysteresis_px=6.0, min_hits=3)
            out["line_position"].append({
                "model": model_key, "line_y": ly,
                "count_up": rep["counts"]["pos_to_neg"], "count_down": rep["counts"]["neg_to_pos"],
                "count_total": rep["counts"]["total"], "abs_err_total": rep["counts"]["total"] - gt["total"],
            })
        print(f"[ablation] {model_key} hysteresis/line done")

    # ---- confidence sweep via full pipeline ----
    for name in ("yolo11n.pt", "yolo11m.pt"):
        pipe = VehicleCounterPipeline(model_path=f"models/{name}", line=line)
        pipe.warmup()
        for conf in (0.15, 0.25, 0.35, 0.45, 0.55):
            pipe.conf = conf
            stats = pipe.process_video(VIDEO, draw=False, warmup=False)
            m = match_events(GT_SPRING, stats["events"])
            row = {
                "model": name.replace(".pt", ""), "conf": conf,
                "count_up": stats["counts"]["pos_to_neg"], "count_down": stats["counts"]["neg_to_pos"],
                "count_total": stats["counts"]["total"], "abs_err_total": stats["counts"]["total"] - gt["total"],
                "unique_ids": stats["unique_track_ids"],
                "tp": m["tp"], "fp": m["fp"], "fn": m["fn"],
                "precision": m["precision"], "recall": m["recall"], "f1": m["f1"],
                "fps": stats["meta"]["fps_infer_only"],
            }
            out["confidence"].append(row)
            print(f"[ablation] {name} conf={conf}: total={row['count_total']} TP/FP/FN={m['tp']}/{m['fp']}/{m['fn']}")

    (RESULTS / "exp_ablation.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(out["hysteresis"]).to_csv(RESULTS / "exp_ablation_hysteresis.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(out["line_position"]).to_csv(RESULTS / "exp_ablation_line.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(out["confidence"]).to_csv(RESULTS / "exp_ablation_conf.csv", index=False, encoding="utf-8-sig")
    return out


# ---------------------------------------------------------------------- #
# Experiment 4: tracker configuration comparison
# ---------------------------------------------------------------------- #
def exp_tracker() -> pd.DataFrame:
    gt = gt_summary()
    rows = []
    configs = {
        "default_bytetrack": "bytetrack.yaml",
        "custom_vehicle_bytetrack": "configs/bytetrack_vehicle.yaml",
    }
    for name in ("yolo11n.pt", "yolo11s.pt", "yolo11m.pt"):
        for label, tracker in configs.items():
            pipe = VehicleCounterPipeline(model_path=f"models/{name}", tracker=tracker, line=default_line_for(VIDEO))
            stats = pipe.process_video(VIDEO, draw=False, warmup=True)
            m = match_events(GT_SPRING, stats["events"])
            row = {
                "model": name.replace(".pt", ""), "tracker": label,
                "count_up": stats["counts"]["pos_to_neg"], "count_down": stats["counts"]["neg_to_pos"],
                "count_total": stats["counts"]["total"], "abs_err_total": stats["counts"]["total"] - gt["total"],
                "unique_ids": stats["unique_track_ids"],
                "tp": m["tp"], "fp": m["fp"], "fn": m["fn"],
                "precision": m["precision"], "recall": m["recall"], "f1": m["f1"],
            }
            rows.append(row)
            print(f"[tracker] {row['model']} {label}: total={row['count_total']} ids={row['unique_ids']} "
                  f"TP/FP/FN={m['tp']}/{m['fp']}/{m['fn']}")
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "exp_tracker_comparison.csv", index=False, encoding="utf-8-sig")
    (RESULTS / "exp_tracker_comparison.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", choices=["all", "models", "methods", "ablation", "tracker"])
    args = ap.parse_args()
    t0 = time.time()
    if args.exp in ("all", "models"):
        exp_models()
    if args.exp in ("all", "methods"):
        exp_methods()
    if args.exp in ("all", "ablation"):
        exp_ablation()
    if args.exp in ("all", "tracker"):
        exp_tracker()
    print(f"done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
