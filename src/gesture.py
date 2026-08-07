"""
Gesture Recognition and State Machine module for AirWrite CV.
Classifies hand landmarks into system states: IDLE, DRAWING, and FINISHED.
"""

from enum import Enum
from typing import Dict, Tuple, Optional, Any
import numpy as np

from .config import GESTURE_CONFIG


class GestureState(str, Enum):
    """System gesture states."""
    IDLE = "IDLE"
    DRAWING = "DRAWING"
    FINISHED = "FINISHED"
    ERASING = "ERASING"
    RESTART = "RESTART"


class GestureClassifier:
    """
    Geometric heuristic classifier evaluating 21 hand landmarks to identify gestures.
    """

    @staticmethod
    def get_finger_extensions(landmarks: np.ndarray) -> Dict[str, bool]:
        """
        Determine extension status for each finger.

        :param landmarks: (21, 2) NumPy array of pixel coordinates.
        :return: Dict mapping finger names ('thumb', 'index', 'middle', 'ring', 'pinky') to bool.
        """
        if landmarks is None or landmarks.shape != (21, 2):
            return {
                "thumb": False,
                "index": False,
                "middle": False,
                "ring": False,
                "pinky": False,
            }

        wrist = landmarks[0]

        # Finger landmark pairs: (tip_idx, pip_idx)
        finger_pairs = {
            "index": (8, 6),
            "middle": (12, 10),
            "ring": (16, 14),
            "pinky": (20, 18),
        }

        extensions = {}

        # Evaluate 4 main fingers using Euclidean distance from wrist and Y-offset
        for finger_name, (tip_idx, pip_idx) in finger_pairs.items():
            dist_tip = np.linalg.norm(landmarks[tip_idx] - wrist)
            dist_pip = np.linalg.norm(landmarks[pip_idx] - wrist)

            # Extended if fingertip is significantly further from wrist than PIP joint
            # and tip is above or extended relative to PIP
            is_extended = bool(dist_tip > 1.15 * dist_pip)
            extensions[finger_name] = is_extended

        # Evaluate Thumb: Tip (4) distance from MCP (2) / Wrist (0)
        dist_thumb_tip = np.linalg.norm(landmarks[4] - wrist)
        dist_thumb_mcp = np.linalg.norm(landmarks[2] - wrist)
        extensions["thumb"] = bool(dist_thumb_tip > 1.1 * dist_thumb_mcp)

        return extensions

    def classify(self, landmarks: np.ndarray) -> GestureState:
        """
        Classify 21 hand landmarks into a raw GestureState.

        :param landmarks: (21, 2) NumPy array of landmark pixel coordinates.
        :return: Raw classified GestureState.
        """
        ext = self.get_finger_extensions(landmarks)

        # DRAWING: Index finger is extended, while middle, ring, and pinky are folded
        if (
            ext["index"]
            and not ext["middle"]
            and not ext["ring"]
            and not ext["pinky"]
        ):
            return GestureState.DRAWING

        # ERASING: Only Pinky extended
        if (
            not ext["index"]
            and not ext["middle"]
            and not ext["ring"]
            and ext["pinky"]
        ):
            return GestureState.ERASING

        # FINISHED: Fist (all 5 fingers folded / closed)
        if (
            not ext["index"]
            and not ext["middle"]
            and not ext["ring"]
            and not ext["pinky"]
            and not ext["thumb"]
        ):
            return GestureState.FINISHED
            
        # RESTART: Peace sign (Index and Middle extended, Ring and Pinky folded)
        if (
            ext["index"]
            and ext["middle"]
            and not ext["ring"]
            and not ext["pinky"]
        ):
            return GestureState.RESTART

        # IDLE: Any other hand pose
        return GestureState.IDLE


class GestureStateMachine:
    """
    Finite State Machine with frame debouncing to prevent state flickering.
    """

    def __init__(
        self,
        debounce_frames: int = GESTURE_CONFIG["debounce_frames"],
        initial_state: GestureState = GestureState.IDLE,
    ) -> None:
        """
        Initialize state machine.

        :param debounce_frames: Number of consecutive identical frames required to switch state.
        :param initial_state: Initial state of FSM.
        """
        self.debounce_frames = max(1, debounce_frames)
        self.current_state = initial_state
        self._candidate_state = initial_state
        self._candidate_count = 0
        self.classifier = GestureClassifier()

    def update(
        self, landmarks: Optional[np.ndarray]
    ) -> Tuple[GestureState, bool]:
        """
        Process current frame landmarks, evaluate FSM transitions with debouncing.

        :param landmarks: (21, 2) NumPy array of landmarks or None if no hand detected.
        :return: Tuple (current_state, state_changed: bool).
        """
        if landmarks is None or len(landmarks) != 21:
            raw_state = GestureState.IDLE
        else:
            raw_state = self.classifier.classify(landmarks)

        state_changed = False

        if raw_state == self._candidate_state:
            self._candidate_count += 1
        else:
            self._candidate_state = raw_state
            self._candidate_count = 1

        if (
            self._candidate_count >= self.debounce_frames
            and self.current_state != self._candidate_state
        ):
            self.current_state = self._candidate_state
            state_changed = True

        return self.current_state, state_changed

    def reset(self) -> None:
        """Reset state machine to IDLE."""
        self.current_state = GestureState.IDLE
        self._candidate_state = GestureState.IDLE
        self._candidate_count = 0
