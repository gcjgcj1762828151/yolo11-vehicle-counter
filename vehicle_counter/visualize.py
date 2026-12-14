"""Drawing utilities: annotated frames and statistical figures."""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .counter import CrossingEvent, LineCounter, LineSpec

# BGR colours
CLASS_COLORS: Dict[str, Tuple[int, int, int]] = {
    "car": (80, 220, 90),
    "motorcycle": (255, 200, 60),
    "bus": (220, 110, 255),
    "truck": (40, 160, 255),
}
DIRECTION_COLORS: Dict[str, Tuple[int, int, int]] = {
    "pos_to_neg": (255, 210, 40),   # 青色/黄 (BGR) for upward flow
    "neg_to_pos": (60, 90, 255),    # 红橙 for downward flow
}
DEFAULT_COLOR = (200, 200, 200)
LINE_COLOR = (0, 230, 255)  # bright yellow

_FONT_CANDIDATES = [
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\simsun.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
]


def _find_font_path() -> Optional[str]:
    for p in _FONT_CANDIDATES:
        if os.path.exists(p):
            return p
    return None


class Renderer:
    """Draws the counting line, track trajectories, boxes, events and HUD."""

    def __init__(self, line: LineSpec, title: str = "YOLO11 + ByteTrack 车辆越线计数") -> None:
        self.line = line
        self.title = title
        self._font_path = _find_font_path()
        self._font_cache: Dict[int, object] = {}

    # ------------------------------------------------------------------ #
    def _font(self, size: int):
        size = int(size)
        if size not in self._font_cache:
            try:
                from PIL import ImageFont

                if self._font_path:
                    self._font_cache[size] = ImageFont.truetype(self._font_path, size)
                else:
                    self._font_cache[size] = ImageFont.load_default()
            except Exception:
                self._font_cache[size] = None
        return self._font_cache[size]

    def _text(
        self,
        img: np.ndarray,
        text: str,
        org: Tuple[int, int],
        size: int,
        color_bgr: Tuple[int, int, int] = (255, 255, 255),
        bg_bgr: Optional[Tuple[int, int, int]] = None,
        padding: int = 3,
    ) -> None:
        """Draw text (supports Chinese) in-place using PIL."""
        try:
            from PIL import Image, ImageDraw

            font = self._font(size)
            if font is None:
                raise RuntimeError("no font")
            # Work on a small ROI for speed instead of converting whole frame.
            h, w = img.shape[:2]
            # Estimate ROI
            tl = len(text) * size + 20
            th = size * 2 + padding * 2
            x0 = max(0, org[0] - padding)
            y0 = max(0, org[1] - padding)
            x1 = min(w, org[0] + tl)
            y1 = min(h, org[1] + th)
            if x1 <= x0 or y1 <= y0:
                return
            roi = img[y0:y1, x0:x1]
            pil = Image.fromarray(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))
            draw = ImageDraw.Draw(pil)
            ox, oy = org[0] - x0, org[1] - y0
            if bg_bgr is not None:
                bbox = draw.textbbox((ox, oy), text, font=font)
                draw.rectangle(
                    [bbox[0] - padding + 1, bbox[1] - 1, bbox[2] + padding, bbox[3] + padding],
                    fill=(bg_bgr[2], bg_bgr[1], bg_bgr[0]),
                )
            draw.text((ox, oy), text, font=font, fill=(color_bgr[2], color_bgr[1], color_bgr[0]))
            img[y0:y1, x0:x1] = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)
        except Exception:
            # Fallback: ASCII only via OpenCV
            safe = text.encode("ascii", "ignore").decode() or "?"
            cv2.putText(img, safe, org, cv2.FONT_HERSHEY_SIMPLEX, size / 30.0, color_bgr, 1, cv2.LINE_AA)

    # ------------------------------------------------------------------ #
    def draw_line(self, img: np.ndarray) -> None:
        h, w = img.shape[:2]
        a = (int(round(self.line.p1[0] * w)), int(round(self.line.p1[1] * h)))
        b = (int(round(self.line.p2[0] * w)), int(round(self.line.p2[1] * h)))
        cv2.line(img, a, b, (20, 20, 20), max(6, h // 90), cv2.LINE_AA)
        cv2.line(img, a, b, LINE_COLOR, max(3, h // 180), cv2.LINE_AA)
        cv2.circle(img, a, max(5, h // 100), LINE_COLOR, -1, cv2.LINE_AA)
        cv2.circle(img, b, max(5, h // 100), LINE_COLOR, -1, cv2.LINE_AA)

        dx, dy = b[0] - a[0], b[1] - a[1]
        L = math.hypot(dx, dy)
        if L < 1e-6:
            return
        # Unit normal pointing to positive side (+1) is (-dy, dx) / L.
        nx, ny = -dy / L, dx / L
        arrow_len = max(14, h // 28)
        for frac, direction in ((0.30, "pos_to_neg"), (0.70, "neg_to_pos")):
            cx = a[0] + frac * dx
            cy = a[1] + frac * dy
            color = DIRECTION_COLORS[direction]
            sign = -1.0 if direction == "pos_to_neg" else 1.0  # motion goes toward opposite side
            start_off = 12 * (1 if direction == "neg_to_pos" else -1)
            sx, sy = cx + nx * start_off, cy + ny * start_off
            # Arrow starts on the source side and points across the line.
            if direction == "pos_to_neg":
                # source side is positive normal; arrow points along -n
                p0 = (int(cx + nx * arrow_len), int(cy + ny * arrow_len))
                p1 = (int(cx - nx * 4), int(cy - ny * 4))
            else:
                p0 = (int(cx - nx * arrow_len), int(cy - ny * arrow_len))
                p1 = (int(cx + nx * 4), int(cy + ny * 4))
            cv2.arrowedLine(img, p0, p1, (20, 20, 20), max(5, h // 120), cv2.LINE_AA, tipLength=0.35)
            cv2.arrowedLine(img, p0, p1, color, max(3, h // 200), cv2.LINE_AA, tipLength=0.35)

    # ------------------------------------------------------------------ #
    def draw_frame(
        self,
        frame: np.ndarray,
        detections: Sequence[dict],
        counter: LineCounter,
        counts: Dict[str, int],
        recent_events: Sequence[CrossingEvent],
        frame_idx: int,
        time_s: float,
        fps: float = 0.0,
    ) -> np.ndarray:
        img = frame.copy()
        h, w = img.shape[:2]
        self.draw_line(img)

        # ---- trajectories -------------------------------------------------
        for tid, st in counter.tracks.items():
            pts = st.history
            if len(pts) < 2:
                continue
            base = CLASS_COLORS.get(st.cls_name, DEFAULT_COLOR)
            color = DIRECTION_COLORS.get(st.last_crossed_direction or "", base)
            n = len(pts)
            for i in range(1, n):
                alpha = 0.25 + 0.75 * (i / n)
                c = tuple(int(v * alpha) for v in color)
                p0 = (int(pts[i - 1][2]), int(pts[i - 1][3]))
                p1 = (int(pts[i][2]), int(pts[i][3]))
                cv2.line(img, p0, p1, c, max(2, h // 260), cv2.LINE_AA)

        # ---- bounding boxes ----------------------------------------------
        box_thick = max(2, h // 250)
        label_size = max(11, int(h / 42))
        for det in detections:
            x1, y1, x2, y2 = (int(v) for v in det["box"])
            cls_name = det.get("cls_name", "?")
            color = CLASS_COLORS.get(cls_name, DEFAULT_COLOR)
            cv2.rectangle(img, (x1, y1), (x2, y2), (15, 15, 15), box_thick + 2, cv2.LINE_AA)
            cv2.rectangle(img, (x1, y1), (x2, y2), color, box_thick, cv2.LINE_AA)
            tid = det.get("track_id")
            label = f"{cls_name} #{tid}" if tid is not None else f"{cls_name} {det.get('conf', 0):.2f}"
            ly = max(label_size + 4, y1 - 2)
            self._text(img, label, (x1, ly - label_size - 2), label_size, (255, 255, 255), bg_bgr=color)

        # ---- crossing ripples ---------------------------------------------
        for ev in recent_events:
            age = frame_idx - ev.frame
            if age < 0 or age > 10:
                continue
            cx, cy = int(ev.point[0] * w), int(ev.point[1] * h)
            radius = 10 + age * 4
            color = DIRECTION_COLORS.get(ev.direction, (255, 255, 255))
            thick = max(1, 3 - age // 4)
            cv2.circle(img, (cx, cy), radius, color, thick, cv2.LINE_AA)

        # ---- HUD panel ------------------------------------------------------
        panel_w = int(min(w * 0.46, 430 * w / 1280 * 1.0 + 220))
        panel_w = max(250, panel_w)
        panel_h = max(130, int(h * 0.30))
        overlay = img.copy()
        cv2.rectangle(overlay, (12, 12), (12 + panel_w, 12 + panel_h), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.62, img, 0.38, 0, img)

        title_size = max(14, int(h / 34))
        big_size = max(18, int(h / 20))
        small_size = max(12, int(h / 44))
        y = 12 + title_size + 4
        self._text(img, self.title, (24, y), title_size, (255, 255, 255))

        pos_label = self.line.label_pos_to_neg
        neg_label = self.line.label_neg_to_pos
        y += big_size + 14
        self._text(
            img,
            f"↑ {pos_label}: {counts.get('pos_to_neg', 0)}",
            (24, y),
            big_size,
            DIRECTION_COLORS["pos_to_neg"],
        )
        y += big_size + 10
        self._text(
            img,
            f"↓ {neg_label}: {counts.get('neg_to_pos', 0)}",
            (24, y),
            big_size,
            DIRECTION_COLORS["neg_to_pos"],
        )
        y += big_size + 6
        active = len(detections)
        info = f"合计 {counts.get('total', 0)}  |  当前 {active} 辆  |  {time_s:5.1f}s"
        if fps > 0:
            info += f"  |  {fps:4.1f} FPS"
        self._text(img, info, (24, y), small_size, (230, 230, 230))
        return img


# ---------------------------------------------------------------------- #
# Statistical figures
# ---------------------------------------------------------------------- #
def _setup_matplotlib():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    fp = _find_font_path()
    if fp:
        try:
            font_manager.fontManager.addfont(fp)
            name = font_manager.FontProperties(fname=fp).get_name()
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
        except Exception:
            pass
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def save_stats_figure(result: dict, out_png: Path) -> Optional[Path]:
    """Create a 3-panel summary figure (cumulative counts, active, classes)."""
    try:
        plt = _setup_matplotlib()
    except Exception:
        return None
    timeline = result.get("timeline", {})
    t = np.asarray(timeline.get("time_s", []), dtype=float)
    if t.size == 0:
        return None
    cum_pos = np.asarray(timeline.get("cum_pos_to_neg", []), dtype=float)
    cum_neg = np.asarray(timeline.get("cum_neg_to_pos", []), dtype=float)
    active = np.asarray(timeline.get("active", []), dtype=float)
    events = result.get("events", [])
    line = result.get("config", {}).get("line", {})
    pos_label = line.get("label_pos_to_neg", "pos_to_neg")
    neg_label = line.get("label_neg_to_pos", "neg_to_pos")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), dpi=130)

    ax = axes[0]
    ax.step(t, cum_pos, where="post", label=f"{pos_label} ({int(cum_pos[-1]) if cum_pos.size else 0})", color="#1f77b4", lw=2)
    ax.step(t, cum_neg, where="post", label=f"{neg_label} ({int(cum_neg[-1]) if cum_neg.size else 0})", color="#d62728", lw=2)
    ax.step(t, cum_pos + cum_neg, where="post", label=f"合计 ({int(result.get('counts', {}).get('total', 0))})", color="#2ca02c", lw=2, ls="--")
    ax.set_xlabel("时间 (s)")
    ax.set_ylabel("累计计数 (辆)")
    ax.set_title("累计越线计数曲线")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.fill_between(t, active, color="#4c78a8", alpha=0.45, step="mid")
    ax.plot(t, active, color="#1f4e79", lw=0.8)
    ax.set_xlabel("时间 (s)")
    ax.set_ylabel("画面内车辆数")
    ax.set_title("逐帧活动车辆数")
    ax.grid(alpha=0.3)

    ax = axes[2]
    by_class = result.get("counts_by_class", {})
    if by_class:
        names = list(by_class.keys())
        v_pos = [by_class[n].get("pos_to_neg", 0) for n in names]
        v_neg = [by_class[n].get("neg_to_pos", 0) for n in names]
        y_pos = np.arange(len(names))
        ax.barh(y_pos + 0.18, v_pos, height=0.34, color="#1f77b4", label=pos_label)
        ax.barh(y_pos - 0.18, v_neg, height=0.34, color="#d62728", label=neg_label)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(names)
        for i, n in enumerate(names):
            ax.text(v_pos[i] + 0.1, i + 0.18, str(v_pos[i]), va="center", fontsize=8)
            ax.text(v_neg[i] + 0.1, i - 0.18, str(v_neg[i]), va="center", fontsize=8)
        ax.set_xlabel("越线数量 (辆)")
        ax.set_title("各类别计数")
        ax.legend(fontsize=8)
    else:
        ax.text(0.5, 0.5, "无事件", ha="center", va="center")
        ax.set_axis_off()
    ax.grid(alpha=0.3, axis="x")

    fig.tight_layout()
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)
    return out_png
