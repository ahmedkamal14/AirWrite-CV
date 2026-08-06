"""
AirWrite CV package.
Virtual-canvas handwriting recognition and hand-tracking system.
"""

from .camera import CameraStream
from .config import CAMERA_CONFIG, DISPLAY_CONFIG

__all__ = ["CameraStream", "CAMERA_CONFIG", "DISPLAY_CONFIG"]
