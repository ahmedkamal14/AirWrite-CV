"""
AirWrite CV package.
Virtual-canvas handwriting recognition and hand-tracking system.
"""

from .camera import CameraStream
from .hand_tracker import HandTracker
from .config import CAMERA_CONFIG, DISPLAY_CONFIG, HAND_TRACKER_CONFIG

__all__ = [
    "CameraStream",
    "HandTracker",
    "CAMERA_CONFIG",
    "DISPLAY_CONFIG",
    "HAND_TRACKER_CONFIG",
]
