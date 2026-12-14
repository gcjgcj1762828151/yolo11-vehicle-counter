"""End-to-end video processing pipeline: YOLO11 detection + ByteTrack tracking + line counting."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import cv2
import numpy as np

from .counter import CrossingEvent, LineCounter, LineSpec
from .utils import (
    ascii_io_path,
    move_into_place,
    resolve_project_path,
    safe_output_path,
)
from .visualize import Renderer, save_stats_figure

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TRACKER = PROJECT_ROOT / "configs" / "bytetrack_vehicle.yaml"

# COCO class ids for road vehicles
VEHICLE_CLASS_IDS = (2, 3, 5, 7)  # car, motorcycle, bus, truck
VEHICLE_CLASS_NAMES = ("car", "motorcycle", "bus", "truck")


def default_line_for(video_name: str) -> LineSpec:
    """Return a sensible default counting line for the bundled sample videos."""
    name = str(video_name).lower()
    if "winter" in name:
        return LineSpec((0.03, 0.66), (0.97, 0.66), "上行 (驶离)", "下行 (驶来)")
    if "overhead" in name:
        return LineSpec((0.04, 0.55), (0.96, 0.55), "上行 (驶离)", "下行 (驶来)")
    # highway_spring / generic highway footage
    return LineSpec((0.03, 0.62), (0.97, 0.62), "上行 (驶离)", "下行 (驶来)")


def transcode_to_h264(src: Path, dst: Path) -> bool:
    """Re-encode an OpenCV mp4v file to browser-friendly H.264 using imageio-ffmpeg."""
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        cmd = [
            exe,
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(src),
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "23",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-an",
            str(dst),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        return proc.returncode == 0 and Path(dst).exists() and Path(dst).stat().st_size > 0
    except Exception:
        return False


def _count_params_m(model) -> Optional[float]:
    try:
        inner = getattr(model, "model", None)
        if inner is None:
            return None
        return round(sum(p.numel() for p in inner.parameters()) / 1e6, 2)
    except Exception:
        return None


class VehicleCounterPipeline:
    """Wrapper around ``ultralytics.YOLO`` adding ByteTrack tracking and line counting."""

    def __init__(
        self,
        model_path: str | Path = "models/yolo11n.pt",
        conf: float = 0.25,
        iou: float = 0.5,
        imgsz: int = 640,
        classes: Sequence[int] = VEHICLE_CLASS_IDS,
        tracker: str | Path = DEFAULT_TRACKER,
        device: str | int = 0,
        line: Optional[LineSpec] = None,
        hysteresis_px: float = 6.0,
        min_hits: int = 3,
        anchor: str = "center",
        max_age: int = 150,
    ) -> None:
        from ultralytics import YOLO  # imported lazily for faster unit tests

        self.model_path = str(resolve_project_path(model_path))
        self.conf = float(conf)
        self.iou = float(iou)
        self.imgsz = int(imgsz)
        self.classes = tuple(int(c) for c in classes)
        tracker_path = resolve_project_path(tracker)
        if tracker_path.exists():
            self.tracker = str(tracker_path)
        else:
            # Built-in Ultralytics tracker name such as "bytetrack.yaml"
            self.tracker = str(tracker)
        self.device = device
        self.line = line or LineSpec()
        self.hysteresis_px = float(hysteresis_px)
        self.min_hits = int(min_hits)
        self.anchor = anchor
        self.max_age = int(max_age)
        self.model = YOLO(self.model_path)
        self._warmed_up = False

    # ------------------------------------------------------------------ #
    def warmup(self) -> None:
        """One dummy forward pass so CUDA kernels / cuDNN autotune are not timed."""
        if self._warmed_up:
            return
        try:
            dummy = np.zeros((480, 640, 3), dtype=np.uint8)
            self.model.predict(dummy, imgsz=self.imgsz, device=self.device, verbose=False)
            self.model.predictor = None
        except Exception:
            pass
        self._warmed_up = True

    def _parse_detections(self, result, names: Dict[int, str]) -> List[dict]:
        dets: List[dict] = []
        boxes = result.boxes
        if boxes is None or boxes.id is None:
            return dets
        xyxy = boxes.xyxy.cpu().numpy()
        ids = boxes.id.cpu().numpy().astype(int)
        clss = boxes.cls.cpu().numpy().astype(int)
        confs = boxes.conf.cpu().numpy()
        for box, tid, c, cf in zip(xyxy, ids, clss, confs):
            cls_name = names.get(int(c), str(int(c)))
            if cls_name not in VEHICLE_CLASS_NAMES:
                continue
            dets.append(
                {
                    "box": (float(box[0]), float(box[1]), float(box[2]), float(box[3])),
                    "track_id": int(tid),
                    "cls_id": int(c),
                    "cls_name": cls_name,
                    "conf": float(cf),
                }
            )
        return dets

    # ------------------------------------------------------------------ #
    def process_video(
        self,
        video_path: str | Path,
        output_path: Optional[str | Path] = None,
        stats_png: Optional[str | Path] = None,
        stats_json: Optional[str | Path] = None,
        draw: bool = True,
        max_frames: Optional[int] = None,
        progress_cb: Optional[Callable[[float], None]] = None,
        warmup: bool = True,
        transcode: bool = True,
    ) -> dict:
        """Run detection + tracking + counting on a video file.

        Returns a JSON-serialisable statistics dictionary.
        """
        video_path = resolve_project_path(video_path)
        if not video_path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")

        if warmup:
            self.warmup()
        # Fresh predictor -> resets ByteTrack state so every run starts from ID 1.
        # reset_callbacks() removes tracker callbacks registered by a previous
        # run on this model instance; otherwise register_tracker() would add a
        # duplicate callback and tracker.update() would run twice per frame.
        try:
            self.model.reset_callbacks()
            self.model.predictor = None
        except Exception:
            pass
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass

        counter = LineCounter(
            line=self.line,
            hysteresis_px=self.hysteresis_px,
            min_hits=self.min_hits,
            max_age=self.max_age,
            anchor=self.anchor,
        )
        renderer = Renderer(self.line) if draw else None
        names = self.model.names if isinstance(self.model.names, dict) else dict(enumerate(self.model.names))

        out_writer = None
        out_tmp_dir: Optional[Path] = None
        out_tmp_video: Optional[Path] = None
        out_final_ascii: Optional[Path] = None

        if output_path is not None:
            # Always write the raw mp4v into an ASCII temp location first.
            import tempfile

            out_tmp_dir = Path(tempfile.gettempdir()) / "vc_ascii_io"
            out_tmp_dir.mkdir(parents=True, exist_ok=True)
            out_tmp_video = out_tmp_dir / f"raw_{int(time.time() * 1000)}.mp4"

        seen_ids = set()
        timeline = {"frames": [], "time_s": [], "active": [], "cum_pos_to_neg": [], "cum_neg_to_pos": []}
        infer_times: List[float] = []
        preprocess_ms: List[float] = []
        inference_ms: List[float] = []
        postprocess_ms: List[float] = []

        t_wall_start = time.perf_counter()
        frames_processed = 0
        fps_smooth = 0.0
        last_frame_t = None

        with ascii_io_path(video_path) as (rd_path, _):
            cap = cv2.VideoCapture(str(rd_path))
            if not cap.isOpened():
                raise FileNotFoundError(f"Cannot open video: {video_path}")
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
            total_frames_hint = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
            if output_path is not None and out_tmp_video is not None:
                out_writer = cv2.VideoWriter(
                    str(out_tmp_video),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    fps,
                    (width, height),
                )

            frame_idx = 0
            try:
                while True:
                    if max_frames is not None and frame_idx >= max_frames:
                        break
                    ok, frame = cap.read()
                    if not ok:
                        break
                    time_s = frame_idx / fps

                    t0 = time.perf_counter()
                    results = self.model.track(
                        frame,
                        persist=True,
                        conf=self.conf,
                        iou=self.iou,
                        imgsz=self.imgsz,
                        classes=list(self.classes),
                        tracker=self.tracker,
                        device=self.device,
                        verbose=False,
                    )
                    t_infer = time.perf_counter() - t0
                    infer_times.append(t_infer)

                    result = results[0]
                    if hasattr(result, "speed") and isinstance(result.speed, dict):
                        preprocess_ms.append(float(result.speed.get("preprocess", 0.0)))
                        inference_ms.append(float(result.speed.get("inference", 0.0)))
                        postprocess_ms.append(float(result.speed.get("postprocess", 0.0)))

                    dets = self._parse_detections(result, names)
                    for d in dets:
                        seen_ids.add(d["track_id"])
                    new_events = counter.update(dets, frame_idx, time_s, frame.shape)
                    counts = counter.counts()

                    timeline["frames"].append(frame_idx)
                    timeline["time_s"].append(round(time_s, 4))
                    timeline["active"].append(len(dets))
                    timeline["cum_pos_to_neg"].append(counts["pos_to_neg"])
                    timeline["cum_neg_to_pos"].append(counts["neg_to_pos"])

                    if out_writer is not None and renderer is not None:
                        now = time.perf_counter()
                        if last_frame_t is not None and now > last_frame_t:
                            inst_fps = 1.0 / (now - last_frame_t)
                            fps_smooth = inst_fps if fps_smooth == 0 else 0.9 * fps_smooth + 0.1 * inst_fps
                        last_frame_t = now
                        annotated = renderer.draw_frame(
                            frame,
                            dets,
                            counter,
                            counts,
                            counter.events,
                            frame_idx,
                            time_s,
                            fps=fps_smooth,
                        )
                        out_writer.write(annotated)

                    frames_processed += 1
                    frame_idx += 1
                    if progress_cb is not None and frame_idx % 5 == 0:
                        denom = max_frames or total_frames_hint or 1
                        try:
                            progress_cb(min(1.0, frame_idx / denom))
                        except Exception:
                            pass
            finally:
                cap.release()
                if out_writer is not None:
                    out_writer.release()

        t_wall = time.perf_counter() - t_wall_start

        # ---- finalize video output ------------------------------------
        final_video_path: Optional[str] = None
        if output_path is not None and out_tmp_video is not None and out_tmp_video.exists():
            dest = resolve_project_path(output_path)
            dst_tmp = safe_output_path(dest)
            if dst_tmp.suffix.lower() != ".mp4":
                dst_tmp = dst_tmp.with_suffix(".mp4")
            success = False
            if transcode:
                success = transcode_to_h264(out_tmp_video, dst_tmp)
            if not success:
                import shutil

                shutil.copy2(out_tmp_video, dst_tmp)
            move_into_place(dst_tmp, dest)
            try:
                out_tmp_video.unlink()
            except OSError:
                pass
            final_video_path = str(dest)

        # ---- timing / memory ------------------------------------------
        gpu_peak_mb = None
        try:
            import torch

            if torch.cuda.is_available():
                gpu_peak_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
        except Exception:
            pass

        duration_processed = frames_processed / fps if fps > 0 else 0.0
        n = max(1, len(infer_times))
        counts = counter.counts()
        events_sorted = sorted(counter.events, key=lambda e: e.time)

        stats = {
            "meta": {
                "video": video_path.name,
                "width": width,
                "height": height,
                "fps": fps,
                "frames_processed": frames_processed,
                "duration_processed_s": round(duration_processed, 2),
                "wall_time_s": round(t_wall, 3),
                "fps_e2e": round(frames_processed / t_wall, 2) if t_wall > 0 else 0.0,
                "fps_infer_only": round(frames_processed / sum(infer_times), 2) if sum(infer_times) > 0 else 0.0,
                "track_call_ms": round(1000.0 * sum(infer_times) / n, 2),
                "preprocess_ms": round(float(np.mean(preprocess_ms)), 2) if preprocess_ms else None,
                "inference_ms": round(float(np.mean(inference_ms)), 2) if inference_ms else None,
                "postprocess_ms": round(float(np.mean(postprocess_ms)), 2) if postprocess_ms else None,
                "peak_gpu_mb": gpu_peak_mb,
                "params_m": _count_params_m(self.model),
                "weights_mb": round(Path(self.model_path).stat().st_size / (1024 * 1024), 2)
                if Path(self.model_path).exists()
                else None,
                "output_video": final_video_path,
            },
            "config": {
                "model": Path(self.model_path).name,
                "conf": self.conf,
                "iou": self.iou,
                "imgsz": self.imgsz,
                "classes": list(self.classes),
                "tracker": Path(self.tracker).name,
                "line": {
                    "p1": list(self.line.p1),
                    "p2": list(self.line.p2),
                    "label_pos_to_neg": self.line.label_pos_to_neg,
                    "label_neg_to_pos": self.line.label_neg_to_pos,
                },
                "hysteresis_px": self.hysteresis_px,
                "min_hits": self.min_hits,
                "anchor": self.anchor,
            },
            "counts": {
                "pos_to_neg": counts["pos_to_neg"],
                "neg_to_pos": counts["neg_to_pos"],
                "total": counts["total"],
                "label_pos_to_neg": self.line.label_pos_to_neg,
                "label_neg_to_pos": self.line.label_neg_to_pos,
            },
            "counts_by_class": counter.counts_by_class(),
            "unique_track_ids": len(seen_ids),
            "events": [e.to_dict() for e in events_sorted],
            "timeline": timeline,
        }

        if stats_json is not None:
            jp = resolve_project_path(stats_json)
            jp.parent.mkdir(parents=True, exist_ok=True)
            jp.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
        if stats_png is not None:
            save_stats_figure(stats, resolve_project_path(stats_png))
        if progress_cb is not None:
            try:
                progress_cb(1.0)
            except Exception:
                pass
        return stats
