"""Stateful virtual-line crossing counter.

Key design decisions (see docs/实验报告.md for the full discussion):

1. Per-track hysteresis band.  A track's committed side is only updated
   when its anchor is farther than ``hysteresis_px`` from the line.  This
   prevents jitter (e.g. a vehicle driving parallel to the line) from
   producing repeated false crossings.
2. Exact segment intersection.  When a committed side flips we intersect
   the motion segment ``last_committed_anchor -> current_anchor`` with the
   *finite* line segment and require ``0 <= u <= 1``, so vehicles passing
   beside the line are not counted.
3. Min-hits confirmation.  Tracks younger than ``min_hits`` frames are
   ignored, suppressing one-frame false-positive detections.
4. Sub-frame crossing time.  The crossing instant is linearly
   interpolated between the two bracketing observations, giving smooth
   timestamps and speed estimates.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, Iterable, List, Optional, Tuple

import numpy as np

from .geometry import segment_line_intersection, signed_distance, side_value

Point = Tuple[float, float]


@dataclass
class LineSpec:
    """Counting line defined in normalised frame coordinates (0..1)."""

    p1: Tuple[float, float] = (0.04, 0.62)
    p2: Tuple[float, float] = (0.96, 0.62)
    # Direction names shown to the user. For a left-to-right horizontal line
    # leading vehicles move upward (side + -> -) and following vehicles move
    # downward (side - -> +).
    label_pos_to_neg: str = "上行 (驶离)"
    label_neg_to_pos: str = "下行 (驶来)"

    def label(self, direction: str) -> str:
        if direction == "pos_to_neg":
            return self.label_pos_to_neg
        if direction == "neg_to_pos":
            return self.label_neg_to_pos
        return direction

    def to_list(self) -> List[List[float]]:
        return [[float(self.p1[0]), float(self.p1[1])], [float(self.p2[0]), float(self.p2[1])]]

    @classmethod
    def from_dict(cls, d: dict) -> "LineSpec":
        p1 = tuple(d.get("p1", (0.04, 0.62)))
        p2 = tuple(d.get("p2", (0.96, 0.62)))
        return cls(
            p1=(float(p1[0]), float(p1[1])),
            p2=(float(p2[0]), float(p2[1])),
            label_pos_to_neg=d.get("label_pos_to_neg", "上行 (驶离)"),
            label_neg_to_pos=d.get("label_neg_to_pos", "下行 (驶来)"),
        )


@dataclass
class CrossingEvent:
    frame: int
    time: float
    track_id: int
    cls_name: str
    direction: str  # "pos_to_neg" or "neg_to_pos"
    direction_label: str
    point: Tuple[float, float]  # normalised crossing point
    speed_px_s: float = 0.0
    track_hits: int = 0

    def to_dict(self) -> dict:
        return {
            "frame": int(self.frame),
            "time_s": round(float(self.time), 4),
            "track_id": int(self.track_id),
            "class": self.cls_name,
            "direction": self.direction,
            "direction_label": self.direction_label,
            "point_norm": [round(float(self.point[0]), 4), round(float(self.point[1]), 4)],
            "speed_px_s": round(float(self.speed_px_s), 2),
            "track_hits": int(self.track_hits),
        }


@dataclass
class TrackState:
    track_id: int
    first_frame: int
    cls_name: str = ""
    conf: float = 1.0
    hits: int = 0
    last_seen_frame: int = 0
    committed_side: int = 0  # -1, 0 (uninitialised / inside band), +1
    last_committed_anchor: Optional[np.ndarray] = None
    last_committed_time: float = 0.0
    anchor: Optional[np.ndarray] = None
    box: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    last_crossed_direction: Optional[str] = None
    history: Deque[Tuple[int, float, float, float]] = field(default_factory=lambda: deque(maxlen=90))


class LineCounter:
    """Counts directional crossings of a virtual line by tracked objects."""

    def __init__(
        self,
        line: Optional[LineSpec] = None,
        hysteresis_px: float = 6.0,
        min_hits: int = 3,
        max_age: int = 150,
        speed_window_s: float = 0.5,
        segment_tol: float = 0.0,
        anchor: str = "center",
    ) -> None:
        self.line = line or LineSpec()
        self.hysteresis_px = float(max(0.0, hysteresis_px))
        self.min_hits = int(max(1, min_hits))
        self.max_age = int(max(1, max_age))
        self.speed_window_s = float(speed_window_s)
        self.segment_tol = float(segment_tol)
        self.anchor = anchor
        self.tracks: Dict[int, TrackState] = {}
        self.events: List[CrossingEvent] = []
        self._frame_index = -1

    # ------------------------------------------------------------------ #
    def reset(self) -> None:
        self.tracks.clear()
        self.events.clear()
        self._frame_index = -1

    def _anchor_point(self, box: Tuple[float, float, float, float]) -> np.ndarray:
        x1, y1, x2, y2 = box
        if self.anchor == "bottom":
            return np.array([(x1 + x2) / 2.0, y2], dtype=float)
        return np.array([(x1 + x2) / 2.0, (y1 + y2) / 2.0], dtype=float)

    def _estimate_speed_px_s(self, state: TrackState, t_cross: float) -> float:
        """Average anchor speed over the last ``speed_window_s`` before crossing."""
        if len(state.history) < 2:
            return 0.0
        t_start = t_cross - self.speed_window_s
        window = [h for h in state.history if h[1] >= t_start]
        if len(window) < 2:
            window = list(state.history)[-2:]
        f0, t0, x0, y0 = window[0]
        f1, t1, x1, y1 = window[-1]
        dt = t1 - t0
        if dt <= 1e-6:
            return 0.0
        return math.hypot(x1 - x0, y1 - y0) / dt

    # ------------------------------------------------------------------ #
    def update(
        self,
        detections: Iterable[dict],
        frame_idx: int,
        time_s: float,
        frame_shape: Tuple[int, ...],
    ) -> List[CrossingEvent]:
        """Feed one frame of tracked detections.

        Parameters
        ----------
        detections : iterable of dict
            Each item has ``track_id`` (int), ``box`` (x1, y1, x2, y2 in
            pixels) and optionally ``cls_name`` / ``conf``.
        frame_idx, time_s : int, float
            Frame number and timestamp in seconds.
        frame_shape : tuple
            ``(H, W, ...)`` of the frame, used to map normalised line
            coordinates into pixels.

        Returns
        -------
        list[CrossingEvent]
            Events produced in this frame (possibly empty).
        """
        h, w = frame_shape[0], frame_shape[1]
        a = np.array([self.line.p1[0] * w, self.line.p1[1] * h], dtype=float)
        b = np.array([self.line.p2[0] * w, self.line.p2[1] * h], dtype=float)
        a_t = (float(a[0]), float(a[1]))
        b_t = (float(b[0]), float(b[1]))

        new_events: List[CrossingEvent] = []
        seen = set()

        for det in detections:
            if det.get("track_id") is None:
                continue
            tid = int(det["track_id"])
            seen.add(tid)
            box = tuple(float(v) for v in det["box"])
            anchor = self._anchor_point(box)

            st = self.tracks.get(tid)
            if st is None:
                st = TrackState(track_id=tid, first_frame=frame_idx)
                self.tracks[tid] = st

            st.hits += 1
            st.last_seen_frame = frame_idx
            if det.get("cls_name"):
                st.cls_name = str(det["cls_name"])
            if det.get("conf") is not None:
                st.conf = float(det["conf"])
            st.box = box  # type: ignore[assignment]
            st.anchor = anchor
            st.history.append((frame_idx, time_s, float(anchor[0]), float(anchor[1])))

            d = signed_distance(a_t, b_t, (float(anchor[0]), float(anchor[1])))
            raw_side = 1 if d > self.hysteresis_px else (-1 if d < -self.hysteresis_px else 0)

            if st.committed_side == 0:
                if raw_side != 0:
                    st.committed_side = raw_side
                    st.last_committed_anchor = anchor.copy()
                    st.last_committed_time = time_s
            elif raw_side != 0 and raw_side != st.committed_side:
                # Committed side flips -> candidate crossing between the last
                # observation on the old side and the current observation.
                p = st.last_committed_anchor if st.last_committed_anchor is not None else anchor
                q = anchor
                res = segment_line_intersection(
                    (float(p[0]), float(p[1])),
                    (float(q[0]), float(q[1])),
                    a_t,
                    b_t,
                )
                if res is not None:
                    t, u, ip = res
                    within_segment = (0.0 - self.segment_tol) <= u <= (1.0 + self.segment_tol)
                    if within_segment and -1e-6 <= t <= 1.0 + 1e-6:
                        if st.hits >= self.min_hits:
                            t_clamped = min(max(t, 0.0), 1.0)
                            t_cross = st.last_committed_time + t_clamped * (time_s - st.last_committed_time)
                            direction = "pos_to_neg" if st.committed_side == 1 else "neg_to_pos"
                            speed = self._estimate_speed_px_s(st, t_cross)
                            ev = CrossingEvent(
                                frame=frame_idx,
                                time=t_cross,
                                track_id=tid,
                                cls_name=st.cls_name,
                                direction=direction,
                                direction_label=self.line.label(direction),
                                point=(ip[0] / w, ip[1] / h),
                                speed_px_s=speed,
                                track_hits=st.hits,
                            )
                            new_events.append(ev)
                            self.events.append(ev)
                            st.last_crossed_direction = direction
                st.committed_side = raw_side
                st.last_committed_anchor = anchor.copy()
                st.last_committed_time = time_s
            elif raw_side == st.committed_side:
                # Still firmly on the committed side: refresh reference point.
                st.last_committed_anchor = anchor.copy()
                st.last_committed_time = time_s
            # else: anchor is inside the hysteresis band -> keep previous state

        # Prune stale tracks (ByteTrack keeps its own track_buffer; this only
        # bounds memory of our per-track bookkeeping).
        if len(self.tracks) > 0:
            stale = [tid for tid, st in self.tracks.items() if frame_idx - st.last_seen_frame > self.max_age]
            for tid in stale:
                del self.tracks[tid]

        self._frame_index = frame_idx
        return new_events

    # ------------------------------------------------------------------ #
    def counts(self) -> Dict[str, int]:
        c = {"pos_to_neg": 0, "neg_to_pos": 0}
        for ev in self.events:
            c[ev.direction] += 1
        c["total"] = c["pos_to_neg"] + c["neg_to_pos"]
        return c

    def counts_by_class(self) -> Dict[str, Dict[str, int]]:
        out: Dict[str, Dict[str, int]] = {}
        for ev in self.events:
            d = out.setdefault(ev.cls_name or "unknown", {"pos_to_neg": 0, "neg_to_pos": 0, "total": 0})
            d[ev.direction] += 1
            d["total"] += 1
        return out

    def trajectory_points(self, tid: int) -> List[Tuple[float, float]]:
        st = self.tracks.get(tid)
        if st is None:
            return []
        return [(h[2], h[3]) for h in st.history]
