"""Generate report figures from experiment result files."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS = PROJECT_ROOT / "results"
FIG_DIR = RESULTS / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Chinese font
for fp in (r"C:\Windows\Fonts\msyh.ttc", r"C:\Windows\Fonts\simhei.ttf"):
    if os.path.exists(fp):
        from matplotlib import font_manager

        font_manager.fontManager.addfont(fp)
        name = font_manager.FontProperties(fname=fp).get_name()
        plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
        break
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150

C_UP = "#1f77b4"
C_DOWN = "#d62728"
C_TOTAL = "#2ca02c"
C_GT = "#333333"


def fig_model_comparison():
    df = pd.read_csv(RESULTS / "exp_model_comparison.csv")
    fig, axes = plt.subplots(1, 4, figsize=(17, 3.8))
    x = np.arange(len(df))
    w = 0.35
    ax = axes[0]
    ax.bar(x - w / 2, df["count_up"], w, label="预测 上行", color=C_UP)
    ax.bar(x + w / 2, df["count_down"], w, label="预测 下行", color=C_DOWN)
    gt_up, gt_down = 13, 15
    ax.axhline(gt_up, color=C_UP, ls="--", lw=1.2, label=f"真值 上行={gt_up}")
    ax.axhline(gt_down, color=C_DOWN, ls="--", lw=1.2, label=f"真值 下行={gt_down}")
    for i, r in df.iterrows():
        ax.text(i - w / 2, r["count_up"] + 0.2, int(r["count_up"]), ha="center", fontsize=9)
        ax.text(i + w / 2, r["count_down"] + 0.2, int(r["count_down"]), ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(df["model"])
    ax.set_ylabel("越线计数 (辆)")
    ax.set_ylim(0, 24)
    ax.set_title("(a) 分方向计数 vs 真值")
    ax.legend(fontsize=6.5, loc="upper center", ncol=2, framealpha=0.9)
    ax.grid(alpha=0.3, axis="y")

    ax = axes[1]
    ax.bar(x - w / 2, df["tp"], w, label="TP", color="#2ca02c")
    ax.bar(x + w / 2, df["fp"], w, label="FP (多计)", color="#d62728")
    ax.bar(x - w / 2, df["fn"], w, bottom=df["tp"], label="FN (漏计)", color="#ff7f0e")
    for i, r in df.iterrows():
        ax.text(i, 30.5, f"F1={r['f1']:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(df["model"])
    ax.set_ylim(0, 36)
    ax.set_title("(b) 事件级匹配结果")
    ax.legend(fontsize=6.5, loc="upper center", ncol=3, framealpha=0.9)
    ax.grid(alpha=0.3, axis="y")

    ax = axes[2]
    ax.bar(x, df["fps_infer_only"], 0.5, color="#4c78a8", label="推理跟踪 FPS")
    for i, r in df.iterrows():
        ax.text(i, r["fps_infer_only"] + 1, f"{r['fps_infer_only']:.1f}", ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(df["model"])
    ax.set_ylabel("FPS (RTX 4060, 640)")
    ax.set_title("(c) 处理速度")
    ax.grid(alpha=0.3, axis="y")

    ax = axes[3]
    ax.bar(x, df["peak_gpu_mb"], 0.5, color="#e45756")
    for i, r in df.iterrows():
        ax.text(i, r["peak_gpu_mb"] + 2, f"{r['peak_gpu_mb']:.0f} MB", ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(df["model"])
    ax.set_ylabel("显存峰值 (MB)")
    ax.set_title("(d) 显存占用")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_model_comparison.png")
    plt.close(fig)


def fig_conf_ablation():
    data = json.loads((RESULTS / "exp_ablation.json").read_text(encoding="utf-8"))
    df = pd.DataFrame(data["confidence"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for model, color in (("yolo11n", "#1f77b4"), ("yolo11m", "#d62728")):
        sub = df[df["model"] == model]
        ax = axes[0]
        ax.plot(sub["conf"], sub["count_total"], "o-", color=color, label=model)
        ax = axes[1]
        ax.plot(sub["conf"], sub["f1"], "o-", color=color, label=model)
    axes[0].axhline(28, color=C_GT, ls="--", lw=1.2, label="真值 28")
    axes[0].set_xlabel("置信度阈值 conf")
    axes[0].set_ylabel("总计数 (辆)")
    axes[0].set_title("(a) 总计数随 conf 变化")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)
    axes[1].set_xlabel("置信度阈值 conf")
    axes[1].set_ylabel("事件级 F1")
    axes[1].set_ylim(0.85, 1.01)
    axes[1].set_title("(b) 事件级 F1 随 conf 变化")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_conf_ablation.png")
    plt.close(fig)


def fig_line_ablation():
    data = json.loads((RESULTS / "exp_ablation.json").read_text(encoding="utf-8"))
    df = pd.DataFrame(data["line_position"])
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for model, color in (("yolo11n", "#1f77b4"), ("yolo11m", "#d62728")):
        sub = df[df["model"] == model]
        ax.plot(sub["line_y"], sub["count_total"], "o-", color=color, label=model)
    ax.axhline(28, color=C_GT, ls="--", lw=1.2, label="真值 28")
    ax.axvline(0.62, color="#999999", ls=":", lw=1.2, label="默认线 y=0.62")
    ax.set_xlabel("计数线纵坐标 y（归一化）")
    ax.set_ylabel("总计数 (辆)")
    ax.set_title("计数线位置对计数结果的影响")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_line_ablation.png")
    plt.close(fig)


def fig_hysteresis():
    data = json.loads((RESULTS / "exp_ablation.json").read_text(encoding="utf-8"))
    df = pd.DataFrame(data["hysteresis"])
    fig, ax = plt.subplots(figsize=(7, 3.6))
    x = np.arange(len(df["hysteresis_px"].unique()))
    width = 0.35
    for k, (model, color) in enumerate((("yolo11n", "#1f77b4"), ("yolo11m", "#d62728"))):
        sub = df[df["model"] == model]
        ax.bar(x + (k - 0.5) * width, sub["count_total"], width, color=color, label=model)
    ax.axhline(28, color=C_GT, ls="--", lw=1.2, label="真值 28")
    ax.set_xticks(x)
    ax.set_xticklabels([str(int(v)) for v in sorted(df["hysteresis_px"].unique())])
    ax.set_xlabel("滞回带宽 (px)")
    ax.set_ylabel("总计数 (辆)")
    ax.set_title("滞回带宽对计数的影响（同一跟踪结果重放）")
    ax.set_ylim(20, 32)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_hysteresis.png")
    plt.close(fig)


def fig_methods():
    df = pd.read_csv(RESULTS / "exp_method_comparison.csv")
    models = list(df["model"].unique())
    methods = list(df["method"].unique())
    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(len(models))
    width = 0.8 / len(methods)
    colors = ["#9e9e9e", "#ff9f43", "#feca57", "#2ecc71"]
    for k, m in enumerate(methods):
        sub = df[df["method"] == m]
        vals = [float(sub[sub["model"] == mo]["value"].iloc[0]) if m.startswith("M1") else
                float(sub[sub["model"] == mo]["value"].iloc[0]) for mo in models]
        bars = ax.bar(x + (k - (len(methods) - 1) / 2) * width, vals, width, label=m, color=colors[k % len(colors)])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.1f}" if m.startswith("M1") else f"{int(v)}",
                    ha="center", fontsize=7)
    ax.axhline(28, color=C_GT, ls="--", lw=1.2, label="真值 28 辆")
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylabel("方法输出值（M1 单位为辆/帧，其余为辆）")
    ax.set_title("不同计数方法对比")
    ax.legend(fontsize=7, loc="upper left")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_methods.png")
    plt.close(fig)


def fig_tracker():
    df = pd.read_csv(RESULTS / "exp_tracker_comparison.csv")
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    df["setting"] = df["model"] + "\n" + df["tracker"].str.replace("custom_vehicle_bytetrack", "自定义").str.replace("default_bytetrack", "默认")
    x = np.arange(len(df))
    axes[0].bar(x, df["count_total"], color=["#4c78a8" if "默认" in s else "#59a14f" for s in df["setting"]])
    axes[0].axhline(28, color=C_GT, ls="--", lw=1.2)
    for i, r in df.iterrows():
        axes[0].text(i, r["count_total"] + 0.2, str(int(r["count_total"])), ha="center", fontsize=8)
    axes[0].set_title("(a) 总计数")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(df["setting"], fontsize=7)
    axes[0].grid(alpha=0.3, axis="y")
    axes[1].bar(x, df["unique_ids"], color=["#4c78a8" if "默认" in s else "#59a14f" for s in df["setting"]])
    for i, r in df.iterrows():
        axes[1].text(i, r["unique_ids"] + 0.5, str(int(r["unique_ids"])), ha="center", fontsize=8)
    axes[1].set_title("(b) 出现过的跟踪 ID 总数")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(df["setting"], fontsize=7)
    axes[1].grid(alpha=0.3, axis="y")
    axes[2].bar(x, df["f1"], color=["#4c78a8" if "默认" in s else "#59a14f" for s in df["setting"]])
    for i, r in df.iterrows():
        axes[2].text(i, r["f1"] + 0.002, f"{r['f1']:.3f}", ha="center", fontsize=7)
    axes[2].set_ylim(0.85, 1.01)
    axes[2].set_title("(c) 事件级 F1")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(df["setting"], fontsize=7)
    axes[2].grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_tracker_comparison.png")
    plt.close(fig)


def fig_event_timeline():
    """Compare GT events with predicted events on the time axis."""
    from ground_truth import GT_SPRING

    fig, axes = plt.subplots(4, 1, figsize=(12, 6.5), sharex=True)
    # GT
    for ax, (label, pred, color) in zip(
        axes,
        [("真值 (28)", None, C_GT),
         ("YOLO11n (27)", "exp_model_yolo11n.json", "#1f77b4"),
         ("YOLO11s (28)", "exp_model_yolo11s.json", "#ff7f0e"),
         ("YOLO11m (29)", "exp_model_yolo11m.json", "#d62728")],
    ):
        y_up, y_down = 1.0, 0.0
        if pred is None:
            evs = [{"time_s": e["time_s"], "direction": e["direction"], "x_norm": e["x_norm"]} for e in GT_SPRING]
        else:
            data = json.loads((RESULTS / pred).read_text(encoding="utf-8"))
            evs = [{"time_s": e["time_s"], "direction": e["direction"], "x_norm": e["point_norm"][0]} for e in data["events"]]
        up = [e for e in evs if e["direction"] == "pos_to_neg"]
        down = [e for e in evs if e["direction"] == "neg_to_pos"]
        ax.scatter([e["time_s"] for e in up], [y_up] * len(up), s=50, color=C_UP, marker="^", label="上行 (驶离)")
        ax.scatter([e["time_s"] for e in down], [y_down] * len(down), s=50, color=C_DOWN, marker="v", label="下行 (驶来)")
        # GT ticks for reference
        gt_up = [e["time_s"] for e in GT_SPRING if e["direction"] == "pos_to_neg"]
        gt_down = [e["time_s"] for e in GT_SPRING if e["direction"] == "neg_to_pos"]
        ax.scatter(gt_up, [y_up + 0.25] * len(gt_up), s=14, color="black", marker="|")
        ax.scatter(gt_down, [y_down - 0.25] * len(gt_down), s=14, color="black", marker="|")
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["下行", "上行"], fontsize=8)
        ax.set_ylim(-0.6, 1.5)
        ax.set_ylabel(label, rotation=0, ha="right", va="center", fontsize=9)
        ax.grid(alpha=0.25, axis="x")
    axes[-1].set_xlabel("时间 (s)")
    axes[0].legend(fontsize=7, loc="upper right", ncol=2)
    fig.suptitle("各模型越线事件时间轴（黑色短竖线 = 真值参照）", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_event_timeline.png")
    plt.close(fig)


def fig_architecture():
    """Simple pipeline block diagram."""
    fig, ax = plt.subplots(figsize=(12, 4.2))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 4.2)
    ax.axis("off")
    boxes = [
        (0.3, 2.2, "输入视频\n(任意分辨率)", "#e8f0fe"),
        (2.3, 2.2, "YOLO11 检测\nCOCO 车辆4类\n(car/motorcycle/bus/truck)", "#d9ead3"),
        (4.6, 2.2, "ByteTrack\n多目标跟踪\n(自定义 tracker 配置)", "#fff2cc"),
        (6.9, 2.2, "LineCounter\n虚拟线越线判定\n滞回 + 线段相交 + 最小帧数", "#fce5cd"),
        (9.4, 2.2, "统计与可视化\n分方向/分类计数\n标注视频/曲线/JSON", "#ead1dc"),
    ]
    for x, y, text, color in boxes:
        ax.add_patch(plt.Rectangle((x, y), 1.85, 1.3, facecolor=color, edgecolor="#555555", lw=1.2, zorder=2))
        ax.text(x + 0.925, y + 0.65, text, ha="center", va="center", fontsize=8.5, zorder=3)
    for x in (2.15, 4.45, 6.75, 9.25):
        ax.annotate("", xy=(x + 0.17, 2.85), xytext=(x, 2.85),
                    arrowprops=dict(arrowstyle="-|>", lw=1.6, color="#333333"))
    # lower branch: UI / CLI
    ax.add_patch(plt.Rectangle((2.3, 0.35), 4.15, 0.85, facecolor="#f3f3f3", edgecolor="#777777", lw=1.0))
    ax.text(4.375, 0.775, "扩展应用层：命令行 demo.py  |  Gradio 交互界面 app.py  |  实验脚本 scripts/",
            ha="center", va="center", fontsize=9)
    ax.annotate("", xy=(4.375, 1.2), xytext=(4.375, 2.2),
                arrowprops=dict(arrowstyle="-|>", lw=1.2, color="#777777", ls="--"))
    ax.annotate("", xy=(9.4, 1.2), xytext=(9.4, 2.2),
                arrowprops=dict(arrowstyle="-|>", lw=1.2, color="#777777", ls="--"))
    ax.set_title("系统总体架构：在原 Ultralytics YOLO 项目之上的功能扩展", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_architecture.png")
    plt.close(fig)


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    fig_model_comparison()
    fig_conf_ablation()
    fig_line_ablation()
    fig_hysteresis()
    fig_methods()
    fig_tracker()
    fig_event_timeline()
    fig_architecture()
    print("figures written to", FIG_DIR)
