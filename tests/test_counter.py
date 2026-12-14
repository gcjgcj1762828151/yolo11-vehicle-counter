"""Unit tests for the virtual-line crossing counter (no GPU / model needed)."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vehicle_counter.counter import LineCounter, LineSpec
from vehicle_counter.geometry import segment_line_intersection, signed_distance, side_value

SHAPE = (100, 100, 3)


def det(tid, cx, cy, w=10, h=10, cls="car", conf=0.9):
    return {
        "track_id": tid,
        "box": (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2),
        "cls_name": cls,
        "conf": conf,
    }


class GeometryTests(unittest.TestCase):
    def test_side_value_sign(self):
        line = ((0, 50), (100, 50))
        self.assertGreater(side_value(*line, (50, 80)), 0)  # below the line
        self.assertLess(side_value(*line, (50, 20)), 0)     # above the line
        self.assertAlmostEqual(signed_distance(*line, (50, 80)), 30.0)

    def test_segment_intersection(self):
        res = segment_line_intersection((10, 80), (10, 20), (0, 50), (100, 50))
        self.assertIsNotNone(res)
        t, u, pt = res
        self.assertAlmostEqual(t, 0.5)
        self.assertAlmostEqual(u, 0.1)
        self.assertAlmostEqual(pt[0], 10)
        self.assertAlmostEqual(pt[1], 50)

    def test_parallel_returns_none(self):
        res = segment_line_intersection((0, 0), (10, 0), (0, 5), (10, 5))
        self.assertIsNone(res)


class CounterTests(unittest.TestCase):
    def _counter(self, **kw):
        line = LineSpec((0.0, 0.5), (1.0, 0.5), "up", "down")
        kw.setdefault("hysteresis_px", 6.0)
        kw.setdefault("min_hits", 1)
        return LineCounter(line=line, **kw)

    def test_upward_crossing(self):
        c = self._counter()
        events = []
        # Move upward: cy 80 -> 20 in 10 frames
        for i, cy in enumerate([80, 74, 68, 62, 56, 50, 44, 38, 32, 26, 20]):
            events += c.update([det(1, 50, cy)], i, i * 0.1, SHAPE)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].direction, "pos_to_neg")
        self.assertEqual(events[0].direction_label, "up")
        self.assertAlmostEqual(events[0].point[1], 0.5, places=3)
        self.assertEqual(c.counts(), {"pos_to_neg": 1, "neg_to_pos": 0, "total": 1})

    def test_downward_crossing(self):
        c = self._counter()
        events = []
        for i, cy in enumerate([10, 20, 30, 40, 60, 70, 80]):
            events += c.update([det(7, 50, cy)], i, i * 0.1, SHAPE)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].direction, "neg_to_pos")
        self.assertEqual(events[0].direction_label, "down")

    def test_jitter_around_line_is_not_counted(self):
        c = self._counter(hysteresis_px=8.0)
        events = []
        seq = [46, 53, 47, 52, 48, 51, 45, 54, 49, 50, 44, 56]
        for i, cy in enumerate(seq):
            events += c.update([det(1, 50, cy)], i, i * 0.1, SHAPE)
        self.assertEqual(events, [])

    def test_crossing_outside_segment_is_ignored(self):
        line = LineSpec((0.4, 0.5), (0.6, 0.5))
        c = LineCounter(line=line, hysteresis_px=4.0, min_hits=1)
        events = []
        for i, cy in enumerate([80, 60, 40, 20]):  # x = 0.1, left of segment
            events += c.update([det(1, 10, cy)], i, i * 0.1, SHAPE)
        self.assertEqual(events, [])

    def test_crossing_inside_segment_with_partial_line(self):
        line = LineSpec((0.4, 0.5), (0.6, 0.5))
        c = LineCounter(line=line, hysteresis_px=4.0, min_hits=1)
        events = []
        for i, cy in enumerate([80, 60, 40, 20]):  # x = 0.5, inside segment
            events += c.update([det(1, 50, cy)], i, i * 0.1, SHAPE)
        self.assertEqual(len(events), 1)

    def test_u_turn_counts_twice_in_opposite_directions(self):
        c = self._counter()
        events = []
        ys = [20, 35, 50, 65, 80, 65, 50, 35, 20]  # down then up
        for i, cy in enumerate(ys):
            events += c.update([det(1, 50, cy)], i, i * 0.1, SHAPE)
        self.assertEqual([e.direction for e in events], ["neg_to_pos", "pos_to_neg"])

    def test_min_hits_filters_short_tracks(self):
        c = self._counter(min_hits=3)
        events = []
        # Track exists only 2 frames at crossing
        events += c.update([det(9, 50, 70)], 0, 0.0, SHAPE)
        events += c.update([det(9, 50, 30)], 1, 0.1, SHAPE)
        self.assertEqual(events, [])

    def test_crossing_time_interpolation(self):
        c = self._counter()
        events = []
        # 80 @ t=0, 40 @ t=0.2 -> crosses y=50 at t = 0 + (30/40)*0.2 = 0.15
        events += c.update([det(1, 50, 80)], 0, 0.0, SHAPE)
        events += c.update([det(1, 50, 40)], 1, 0.2, SHAPE)
        self.assertEqual(len(events), 1)
        self.assertAlmostEqual(events[0].time, 0.15, places=3)

    def test_speed_estimate(self):
        c = self._counter()
        events = []
        # 20 px per 0.1 s = 200 px/s
        for i, cy in enumerate([80, 60, 40, 20]):
            events += c.update([det(1, 50, cy)], i, i * 0.1, SHAPE)
        self.assertEqual(len(events), 1)
        self.assertAlmostEqual(events[0].speed_px_s, 200.0, delta=10.0)

    def test_counts_by_class(self):
        c = self._counter()
        for i, cy in enumerate([80, 40]):
            c.update([det(1, 50, cy, cls="car")], i, i * 0.1, SHAPE)
        for i, cy in enumerate([20, 80]):
            c.update([det(2, 50, cy, cls="truck")], i, i * 0.1, SHAPE)
        by_cls = c.counts_by_class()
        self.assertEqual(by_cls["car"]["total"], 1)
        self.assertEqual(by_cls["truck"]["total"], 1)
        self.assertEqual(by_cls["truck"]["neg_to_pos"], 1)

    def test_multiple_tracks_independent(self):
        c = self._counter()
        events = []
        for i, (y1, y2) in enumerate(zip([80, 70, 60, 40, 20], [20, 40, 60, 80, 90])):
            events += c.update([det(1, 30, y1), det(2, 70, y2)], i, i * 0.1, SHAPE)
        self.assertEqual(len(events), 2)
        self.assertEqual({e.direction for e in events}, {"pos_to_neg", "neg_to_pos"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
