"""Gradio web UI for the YOLO11 + ByteTrack vehicle line-crossing counter.

Run:
    python app.py
then open http://127.0.0.1:7860
"""

from __future__ import annotations

import os
import time
from pathlib import Path

# On Windows machines with a system HTTP proxy, Gradio's own startup health
# check of http://127.0.0.1 can be routed through the proxy and fail with 502.
os.environ.setdefault("NO_PROXY", "127.0.0.1,localhost")
os.environ.setdefault("no_proxy", "127.0.0.1,localhost")

import gradio as gr
import pandas as pd

from vehicle_counter import LineSpec, VehicleCounterPipeline, default_line_for
from vehicle_counter.utils import resolve_project_path

PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "ui"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SAMPLES = {
    "高速公路（春季，默认示例）": "assets/highway_spring.mp4",
    "高速公路（冬季，含大货车）": "assets/highway_winter.mp4",
    "停车场（行人/自行车过滤演示）": "assets/parking_lot.mp4",
    "使用上传的视频": None,
}
SAMPLE_LINE_Y = {
    "高速公路（春季，默认示例）": 0.62,
    "高速公路（冬季，含大货车）": 0.66,
    "停车场（行人/自行车过滤演示）": 0.62,
}
MODELS = {
    "YOLO11n（最快，推荐）": "models/yolo11n.pt",
    "YOLO11s（均衡）": "models/yolo11s.pt",
    "YOLO11m（最准，较慢）": "models/yolo11m.pt",
}

_PIPE_CACHE: dict = {}


def get_pipeline(model_label: str, conf: float, line: LineSpec, hysteresis: float, min_hits: int) -> VehicleCounterPipeline:
    key = (
        model_label, round(float(conf), 3), tuple(round(v, 4) for v in line.p1),
        tuple(round(v, 4) for v in line.p2), line.label_pos_to_neg, line.label_neg_to_pos,
        round(float(hysteresis), 1), int(min_hits),
    )
    if key not in _PIPE_CACHE:
        # keep cache small: at most 6 pipelines
        if len(_PIPE_CACHE) >= 6:
            _PIPE_CACHE.pop(next(iter(_PIPE_CACHE)))
        _PIPE_CACHE[key] = VehicleCounterPipeline(
            model_path=MODELS[model_label],
            conf=conf,
            line=line,
            hysteresis_px=hysteresis,
            min_hits=min_hits,
        )
    return _PIPE_CACHE[key]


def on_sample_change(sample: str):
    y = SAMPLE_LINE_Y.get(sample, 0.62)
    return gr.update(value=y)


def analyze(
    sample: str,
    uploaded_video,
    model_label: str,
    conf: float,
    line_y: float,
    line_x1: float,
    line_x2: float,
    label_up: str,
    label_down: str,
    hysteresis: float,
    min_hits: int,
    progress=gr.Progress(),
):
    # ---- resolve input video ------------------------------------------
    if sample == "使用上传的视频":
        if not uploaded_video:
            raise gr.Error("请先在左侧上传一个视频文件，或将“示例视频”切换为内置示例。")
        source = Path(uploaded_video)
    else:
        source = resolve_project_path(SAMPLES[sample])
        if not source.exists():
            raise gr.Error(f"缺少示例视频：{source}")

    if line_x2 <= line_x1:
        raise gr.Error("计数线终点 x2 必须大于起点 x1。")

    line = LineSpec(
        p1=(float(line_x1), float(line_y)),
        p2=(float(line_x2), float(line_y)),
        label_pos_to_neg=(label_up or "上行"),
        label_neg_to_pos=(label_down or "下行"),
    )
    pipe = get_pipeline(model_label, float(conf), line, float(hysteresis), int(min_hits))

    ts = time.strftime("%Y%m%d_%H%M%S")
    out_video = OUTPUT_DIR / f"result_{ts}.mp4"
    out_json = OUTPUT_DIR / f"result_{ts}.json"
    out_png = OUTPUT_DIR / f"result_{ts}.png"

    def cb(p):
        try:
            progress(min(max(float(p), 0.0), 1.0), desc="检测 / 跟踪 / 计数中…")
        except Exception:
            pass

    stats = pipe.process_video(
        source,
        output_path=out_video,
        stats_json=out_json,
        stats_png=out_png,
        draw=True,
        progress_cb=cb,
    )

    meta = stats["meta"]
    counts = stats["counts"]
    by_cls = stats["counts_by_class"]

    md = f"""
### 分析结果：{meta['video']}

| 指标 | 数值 |
|---|---|
| **总越线数** | **{counts['total']} 辆** |
| ↑ {counts['label_pos_to_neg']} | **{counts['pos_to_neg']} 辆** |
| ↓ {counts['label_neg_to_pos']} | **{counts['neg_to_pos']} 辆** |
| 画面中出现过的跟踪 ID 总数 | {stats['unique_track_ids']} |
| 处理帧数 / 时长 | {meta['frames_processed']} 帧 / {meta['duration_processed_s']} s |
| 运行速度 | {meta['fps_e2e']} FPS（端到端） / {meta['fps_infer_only']} FPS（仅推理跟踪） |
| 单帧跟踪耗时 / 推理耗时 | {meta['track_call_ms']} ms / {meta['inference_ms']} ms |
| 显存峰值 | {meta['peak_gpu_mb']} MB |
| 模型 | {stats['config']['model']}，conf={stats['config']['conf']}，iou={stats['config']['iou']} |
| 计数线 | ({line.p1[0]:.2f}, {line.p1[1]:.2f}) → ({line.p2[0]:.2f}, {line.p2[1]:.2f})，滞回 {stats['config']['hysteresis_px']} px |

**按类别统计：** {", ".join(f"{k}: {v['total']} 辆" for k, v in by_cls.items()) or "无越线事件"}
"""

    events = stats["events"]
    if events:
        df = pd.DataFrame([
            {
                "时间(s)": e["time_s"],
                "帧号": e["frame"],
                "跟踪ID": e["track_id"],
                "类别": e["class"],
                "方向": e["direction_label"],
                "越线位置x": round(e["point_norm"][0], 3),
                "速度(px/s)": e["speed_px_s"],
            }
            for e in events
        ])
    else:
        df = pd.DataFrame(columns=["时间(s)", "帧号", "跟踪ID", "类别", "方向", "越线位置x", "速度(px/s)"])

    video_out = str(out_video) if out_video.exists() else None
    png_out = str(out_png) if out_png.exists() else None
    return video_out, md, df, png_out


def build_ui():
    with gr.Blocks(title="YOLO11 + ByteTrack 车辆越线计数系统") as demo:
        gr.Markdown(
            "# 🚗 YOLO11 + ByteTrack 车辆越线计数系统\n"
            "选择内置示例视频或上传自己的视频，调节计数线位置与检测参数，"
            "系统将完成 **车辆检测 → ByteTrack 多目标跟踪 → 虚拟检测线越线计数**，"
            "并输出标注视频、分方向/分类计数与统计图。"
        )
        with gr.Row():
            with gr.Column(scale=1):
                sample = gr.Dropdown(
                    choices=list(SAMPLES.keys()),
                    value="高速公路（春季，默认示例）",
                    label="示例视频",
                )
                uploaded = gr.Video(label="上传视频（示例选“使用上传的视频”时生效）", sources=["upload"])
                model_label = gr.Radio(choices=list(MODELS.keys()), value="YOLO11n（最快，推荐）", label="检测模型")
                with gr.Accordion("计数线与跟踪参数", open=True):
                    line_y = gr.Slider(0.20, 0.80, value=0.62, step=0.01, label="计数线 y（归一化，0 顶部 ~ 1 底部）")
                    with gr.Row():
                        line_x1 = gr.Slider(0.00, 0.50, value=0.03, step=0.01, label="起点 x1")
                        line_x2 = gr.Slider(0.50, 1.00, value=0.97, step=0.01, label="终点 x2")
                    with gr.Row():
                        label_up = gr.Textbox(value="上行 (驶离)", label="正→负 方向名称")
                        label_down = gr.Textbox(value="下行 (驶来)", label="负→正 方向名称")
                    with gr.Row():
                        hysteresis = gr.Slider(0, 24, value=6, step=1, label="滞回带宽 (px)")
                        min_hits = gr.Slider(1, 10, value=3, step=1, label="最少确认帧数")
                conf = gr.Slider(0.05, 0.80, value=0.25, step=0.05, label="检测置信度 conf")
                btn = gr.Button("▶ 开始分析", variant="primary")
                gr.Markdown(
                    "提示：内置示例默认计数线已自动匹配；若切换示例，请点选对应默认 y 值："
                    "春季 0.62、冬季 0.66、停车场 0.62。"
                )
            with gr.Column(scale=2):
                out_video = gr.Video(label="标注结果视频", interactive=False)
                out_md = gr.Markdown("等待分析…")
                out_png = gr.Image(label="统计图", type="filepath", interactive=False)
                out_df = gr.Dataframe(label="越线事件明细", interactive=False, wrap=True)

        sample.change(fn=on_sample_change, inputs=[sample], outputs=[line_y])
        btn.click(
            fn=analyze,
            inputs=[sample, uploaded, model_label, conf, line_y, line_x1, line_x2, label_up, label_down, hysteresis, min_hits],
            outputs=[out_video, out_md, out_df, out_png],
        )
    return demo


if __name__ == "__main__":
    ui = build_ui()
    ui.launch(server_name="127.0.0.1", server_port=7860, inbrowser=False)
