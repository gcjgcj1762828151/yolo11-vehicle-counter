"""Vehicle detection, tracking and virtual-line counting based on YOLO11 + ByteTrack."""

from .counter import CrossingEvent, LineCounter, LineSpec, TrackState
from .geometry import segment_line_intersection, side_value, signed_distance
from .pipeline import VehicleCounterPipeline, default_line_for

__all__ = [
    "CrossingEvent",
    "LineCounter",
    "LineSpec",
    "TrackState",
    "segment_line_intersection",
    "side_value",
    "signed_distance",
    "VehicleCounterPipeline",
    "default_line_for",
]
