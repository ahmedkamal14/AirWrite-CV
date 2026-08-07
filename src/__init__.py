"""
AirWrite CV package.
Virtual-canvas handwriting recognition and hand-tracking system.
"""

from .camera import CameraStream
from .hand_tracker import HandTracker
from .gesture import GestureState, GestureClassifier, GestureStateMachine
from .canvas import VirtualCanvas
from .preprocessor import CharacterPreprocessor
from .dataset import EMNISTDataModule
from .model import SimpleCharCNN
from .predictor import CharacterPredictor
from .config import (
    CAMERA_CONFIG,
    DISPLAY_CONFIG,
    HAND_TRACKER_CONFIG,
    GESTURE_CONFIG,
    CANVAS_CONFIG,
    PREPROCESSOR_CONFIG,
    MODEL_CONFIG,
    EMNIST_CLASSES,
)

__all__ = [
    "CameraStream",
    "HandTracker",
    "GestureState",
    "GestureClassifier",
    "GestureStateMachine",
    "VirtualCanvas",
    "CharacterPreprocessor",
    "EMNISTDataModule",
    "SimpleCharCNN",
    "CharacterPredictor",
    "CAMERA_CONFIG",
    "DISPLAY_CONFIG",
    "HAND_TRACKER_CONFIG",
    "GESTURE_CONFIG",
    "CANVAS_CONFIG",
    "PREPROCESSOR_CONFIG",
    "MODEL_CONFIG",
    "EMNIST_CLASSES",
]
