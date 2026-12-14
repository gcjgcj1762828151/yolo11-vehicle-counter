"""Command-line demo for the YOLO11 + ByteTrack vehicle line-crossing counter.

Example:
    python demo.py --source assets/highway_spring.mp4 --model models/yolo11n.pt
    python demo.py --source assets/highway_winter.mp4 --model models/yolo11m.pt --line-y 0.66
"""

import argparse
import sys
from pathlib import Path

from vehicle_counter import LineSpec, VehicleCounterPipeline, default_line_for
from vehicle_counter.utils import resolve_project_path


def parse_args():
    ap = argparse.ArgumentParser(description="YOLO11 + ByteTrack 车辆越线计数系统")
    ap.add_argument("--source", default="assets/highway_spring.mp4", help="输入视频路径")
    ap.add_argument("--model", default="models/yolo11n.pt", help="YOLO11 权重 (n/s/m)")
    ap.add_argument("--conf", type=float, default=0.25, help="检测置信度阈值")
    ap.add_argument("--iou", type=float, default=0.5, help="NMS IoU 阈值")
    ap.add_argument("--imgsz", type=int, default=640, help="推理输入尺寸")
    ap.add_argument("--line-y", type=float, default=None, help="计数线 y 坐标（归一化 0~1），默认按视频自动选择")
    ap.add_argument("--line-x1", type=float, default=None, help="计数线起点 x（归一化 0~1）")
    ap.add_argument("--line-x2", type=float, default=None, help="计数线终点 x（归一化 0~1）")
    ap.add_argument("--hysteresis", type=float, default=6.0, help="滞回带宽（像素）")
    ap.add_argument("--min-hits", type=int, default=3, help="轨迹确认所需最少帧数")
    ap.add_argument("--output", default=None, help="输出标注视频路径，默认 outputs/demo_<视频名>.mp4")
    ap.add_argument("--no-video", action="store_true", help="不生成标注视频（更快）")
    ap.add_argument("--json", default=None, help="统计结果 JSON 输出路径")
    ap.add_argument("--png", default=None, help="统计图输出路径")
    return ap.parse_args()


def main():
    args = parse_args()
    source = resolve_project_path(args.source)
    if not source.exists():
        print(f"找不到视频文件: {source}")
        sys.exit(1)

    line = default_line_for(source.name)
    if args.line_y is not None:
        line = LineSpec((line.p1[0], args.line_y), (line.p2[0], args.line_y),
                        line.label_pos_to_neg, line.label_neg_to_pos)
    if args.line_x1 is not None or args.line_x2 is not None:
        x1 = args.line_x1 if args.line_x1 is not None else line.p1[0]
        x2 = args.line_x2 if args.line_x2 is not None else line.p2[0]
        line = LineSpec((x1, line.p1[1]), (x2, line.p2[1]),
                        line.label_pos_to_neg, line.label_neg_to_pos)

    stem = source.stem
    out_video = None if args.no_video else (
        args.output or f"outputs/demo_{stem}.mp4"
    )
    stats_json = args.json or f"results/demo_{stem}.json"
    stats_png = args.png or (None if args.no_video else f"results/demo_{stem}_stats.png")

    pipe = VehicleCounterPipeline(
        model_path=args.model,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        line=line,
        hysteresis_px=args.hysteresis,
        min_hits=args.min_hits,
    )
    stats = pipe.process_video(
        source,
        output_path=out_video,
        stats_json=stats_json,
        stats_png=stats_png,
        draw=not args.no_video,
    )

    meta = stats["meta"]
    counts = stats["counts"]
    print("\n================ 车辆越线计数结果 ================")
    print(f"视频: {meta['video']}  {meta['width']}x{meta['height']} @ {meta['fps']:.1f} fps  "
          f"({meta['frames_processed']} 帧, {meta['duration_processed_s']} s)")
    print(f"模型: {stats['config']['model']}  conf={stats['config']['conf']}  iou={stats['config']['iou']}")
    print(f"计数线: ({line.p1[0]:.2f},{line.p1[1]:.2f}) -> ({line.p2[0]:.2f},{line.p2[1]:.2f})  "
          f"滞回={stats['config']['hysteresis_px']} px  min_hits={stats['config']['min_hits']}")
    print("-------------------------------------------------")
    print(f"  ↑ {counts['label_pos_to_neg']}: {counts['pos_to_neg']} 辆")
    print(f"  ↓ {counts['label_neg_to_pos']}: {counts['neg_to_pos']} 辆")
    print(f"  合计: {counts['total']} 辆   (出现过的跟踪 ID 总数: {stats['unique_track_ids']})")
    print("  按类别:", {k: v["total"] for k, v in stats["counts_by_class"].items()})
    print("-------------------------------------------------")
    print(f"  处理速度: {meta['fps_infer_only']} FPS (仅推理跟踪) / {meta['fps_e2e']} FPS (端到端)")
    print(f"  单帧耗时: track调用 {meta['track_call_ms']} ms (inference {meta['inference_ms']} ms)")
    print(f"  显存峰值: {meta['peak_gpu_mb']} MB")
    if stats.get("events"):
        print("\n越线事件明细 (前 40 条):")
        print(f"{'时间(s)':>8} {'帧':>5} {'ID':>5} {'类别':<10} {'方向':<14} {'x位置':>7} {'速度(px/s)':>10}")
        for e in stats["events"][:40]:
            print(f"{e['time_s']:>8.2f} {e['frame']:>5} {e['track_id']:>5} {e['class']:<10} "
                  f"{e['direction_label']:<14} {e['point_norm'][0]:>7.3f} {e['speed_px_s']:>10.1f}")
    if out_video:
        print(f"\n标注视频: {resolve_project_path(out_video)}")
    print(f"统计 JSON: {resolve_project_path(stats_json)}")
    if stats_png:
        print(f"统计图: {resolve_project_path(stats_png)}")


if __name__ == "__main__":
    main()
