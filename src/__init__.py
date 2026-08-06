"""
AirWrite CV package.
Virtual-canvas handwriting recognition and hand-tracking system.
"""

from .camera import CameraStream
from .hand_tracker import HandTracker
from .gesture import GestureState, GestureClassifier, GestureStateMachine
from .config import (
    CAMERA_CONFIG,
    DISPLAY_CONFIG,
    HAND_TRACKER_CONFIG,
    GESTURE_CONFIG,
)

__all__ = [
    "CameraStream",
    "HandTracker",
    "GestureState",
    "GestureClassifier",
    "GestureStateMachine",
    "CAMERA_CONFIG",
    "DISPLAY_CONFIG",
    "HAND_TRACKER_CONFIG",
    "GESTURE_CONFIG",
]
