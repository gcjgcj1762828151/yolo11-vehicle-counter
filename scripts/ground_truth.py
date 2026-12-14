"""Manual ground truth for assets/highway_spring.mp4 (20 s, 601 frames, 1280x720).

Construction procedure (see docs/实验报告.md, 第 4.2 节):
1. The counting line is y = 0.62 (normalised), spanning x = 0.03..0.97.
2. 27 events produced by YOLO11n + ByteTrack were verified one by one with
   frame-level montages (results/verify/events_*.jpg).
3. A cross-model scan (YOLO11n / s / m at several confidence thresholds)
   found one additional real truck crossing at t ~= 17.13 s (right
   carriageway) that YOLO11n undetectably misses (its confidence stays
   < 0.22 while crossing).  It was confirmed by inspecting raw frames
   f500..f528 (results/verify/check_171.jpg).
4. Duplicate flags were inspected and resolved:
     * YOLO11m at t ~= 13.26 s counts the same car twice (two tracks, one
       classified car and one truck -> cross-class duplicate detection);
     * YOLO11s at t ~= 8.94 s splits the same truck into two tracks.
   Both were dropped from ground truth; the physical scenes contain one
   vehicle each.

Total: 28 real crossings = 13 up / pos_to_neg / 驶离 + 15 down / neg_to_pos / 驶来.
"""

# time_s, x_norm (crossing point), direction, class
GT_SPRING = [
    # ---- up / pos_to_neg / 上行(驶离)  (13) ----
    {"time_s": 0.916, "x_norm": 0.669, "direction": "pos_to_neg", "class": "car"},
    {"time_s": 3.076, "x_norm": 0.595, "direction": "pos_to_neg", "class": "car"},
    {"time_s": 4.759, "x_norm": 0.675, "direction": "pos_to_neg", "class": "car"},
    {"time_s": 8.913, "x_norm": 0.672, "direction": "pos_to_neg", "class": "truck"},
    {"time_s": 8.952, "x_norm": 0.584, "direction": "pos_to_neg", "class": "car"},
    {"time_s": 9.323, "x_norm": 0.594, "direction": "pos_to_neg", "class": "car"},
    {"time_s": 10.156, "x_norm": 0.604, "direction": "pos_to_neg", "class": "truck"},
    {"time_s": 10.842, "x_norm": 0.591, "direction": "pos_to_neg", "class": "car"},
    {"time_s": 12.678, "x_norm": 0.594, "direction": "pos_to_neg", "class": "car"},
    {"time_s": 13.268, "x_norm": 0.712, "direction": "pos_to_neg", "class": "truck"},
    {"time_s": 16.526, "x_norm": 0.592, "direction": "pos_to_neg", "class": "car"},
    {"time_s": 17.134, "x_norm": 0.700, "direction": "pos_to_neg", "class": "truck"},
    {"time_s": 18.054, "x_norm": 0.586, "direction": "pos_to_neg", "class": "truck"},
    # ---- down / neg_to_pos / 下行(驶来)  (15) ----
    {"time_s": 2.519, "x_norm": 0.318, "direction": "neg_to_pos", "class": "car"},
    {"time_s": 3.591, "x_norm": 0.293, "direction": "neg_to_pos", "class": "car"},
    {"time_s": 5.119, "x_norm": 0.292, "direction": "neg_to_pos", "class": "car"},
    {"time_s": 6.100, "x_norm": 0.377, "direction": "neg_to_pos", "class": "car"},
    {"time_s": 9.053, "x_norm": 0.293, "direction": "neg_to_pos", "class": "truck"},
    {"time_s": 9.926, "x_norm": 0.384, "direction": "neg_to_pos", "class": "car"},
    {"time_s": 10.289, "x_norm": 0.305, "direction": "neg_to_pos", "class": "car"},
    {"time_s": 11.226, "x_norm": 0.298, "direction": "neg_to_pos", "class": "car"},
    {"time_s": 12.386, "x_norm": 0.305, "direction": "neg_to_pos", "class": "car"},
    {"time_s": 12.527, "x_norm": 0.392, "direction": "neg_to_pos", "class": "car"},
    {"time_s": 13.267, "x_norm": 0.382, "direction": "neg_to_pos", "class": "car"},
    {"time_s": 13.997, "x_norm": 0.381, "direction": "neg_to_pos", "class": "car"},
    {"time_s": 15.286, "x_norm": 0.310, "direction": "neg_to_pos", "class": "car"},
    {"time_s": 16.148, "x_norm": 0.397, "direction": "neg_to_pos", "class": "car"},
    {"time_s": 18.463, "x_norm": 0.320, "direction": "neg_to_pos", "class": "car"},
]


def gt_summary():
    up = sum(1 for e in GT_SPRING if e["direction"] == "pos_to_neg")
    down = sum(1 for e in GT_SPRING if e["direction"] == "neg_to_pos")
    return {"pos_to_neg": up, "neg_to_pos": down, "total": up + down}
