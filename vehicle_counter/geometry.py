"""Pure geometry helpers for virtual-line crossing.

All functions are coordinate-system agnostic: they work on pixel
coordinates or normalised [0, 1] coordinates as long as the caller
uses one consistent system.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

Point = Tuple[float, float]


def side_value(p1: Point, p2: Point, point: Point) -> float:
    """Signed 2-D cross product of directed line (p1 -> p2) and vector (p1 -> point).

    Positive means ``point`` lies on the left side of the directed line
    when the y-axis points down (image coordinates), i.e. "below" a
    left-to-right horizontal line.
    """
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    return dx * (point[1] - p1[1]) - dy * (point[0] - p1[0])


def signed_distance(p1: Point, p2: Point, point: Point) -> float:
    """Perpendicular signed distance from ``point`` to the infinite line p1-p2."""
    length = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
    if length < 1e-12:
        raise ValueError("Counting line endpoints must be distinct.")
    return side_value(p1, p2, point) / length


def segment_line_intersection(
    p: Point, q: Point, a: Point, b: Point
) -> Optional[Tuple[float, float, Point]]:
    """Intersect motion segment p->q with the counting line segment a->b.

    Returns ``(t, u, point)`` where
      * ``t`` in [0, 1] parametrises ``p + t * (q - p)``,
      * ``u`` in [0, 1] parametrises ``a + u * (b - a)``,
      * ``point`` is the intersection coordinates.
    Returns ``None`` for parallel / degenerate segments.
    """
    rx, ry = q[0] - p[0], q[1] - p[1]
    sx, sy = b[0] - a[0], b[1] - a[1]
    denom = rx * sy - ry * sx
    if abs(denom) < 1e-12:
        return None
    ax, ay = a[0] - p[0], a[1] - p[1]
    t = (ax * sy - ay * sx) / denom
    u = (ax * ry - ay * rx) / denom
    point = (p[0] + t * rx, p[1] + t * ry)
    return t, u, point
