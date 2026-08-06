"""
HandTracker module for hand detection, landmark extraction, and skeletal visualization
using MediaPipe Tasks API (HandLandmarker).
"""

import os
from typing import Tuple, Optional, Any, List
import urllib.request
import cv2
import numpy as np
import mediapipe as mp

from .config import HAND_TRACKER_CONFIG

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
MODEL_DEFAULT_PATH = os.path.join("models", "hand_landmarker.task")


def ensure_model_file(model_path: str = MODEL_DEFAULT_PATH) -> str:
    """Ensure hand landmarker model asset exists locally, downloading if necessary."""
    if not os.path.exists(model_path):
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        print(f"[INFO] Downloading MediaPipe Hand Landmarker model to {model_path}...")
        urllib.request.urlretrieve(MODEL_URL, model_path)
        print("[INFO] Download complete.")
    return model_path


class HandTracker:
    """
    Wrapper around MediaPipe HandLandmarker for 21-landmark tracking and visualization.
    """

    def __init__(
        self,
        model_path: str = MODEL_DEFAULT_PATH,
        max_num_hands: int = HAND_TRACKER_CONFIG["max_num_hands"],
        min_detection_confidence: float = HAND_TRACKER_CONFIG["min_detection_confidence"],
        min_tracking_confidence: float = HAND_TRACKER_CONFIG["min_tracking_confidence"],
        landmark_color: Tuple[int, int, int] = HAND_TRACKER_CONFIG["landmark_color"],
        connection_color: Tuple[int, int, int] = HAND_TRACKER_CONFIG["connection_color"],
        joint_radius: int = HAND_TRACKER_CONFIG["joint_radius"],
        connection_thickness: int = HAND_TRACKER_CONFIG["connection_thickness"],
    ) -> None:
        """
        Initialize MediaPipe HandLandmarker.

        :param model_path: Path to hand_landmarker.task asset bundle.
        :param max_num_hands: Maximum number of hands to detect.
        :param min_detection_confidence: Minimum confidence threshold for detection.
        :param min_tracking_confidence: Minimum confidence threshold for tracking.
        :param landmark_color: BGR tuple for landmark joints.
        :param connection_color: BGR tuple for skeletal bone connections.
        :param joint_radius: Circle radius in pixels for drawing joints.
        :param connection_thickness: Line thickness in pixels for drawing bones.
        """
        self.model_path = ensure_model_file(model_path)
        self.max_num_hands = max_num_hands
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence
        self.landmark_color = landmark_color
        self.connection_color = connection_color
        self.joint_radius = joint_radius
        self.connection_thickness = connection_thickness

        self.hand_connections = mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS

        base_options = mp.tasks.BaseOptions(model_asset_path=self.model_path)
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_hands=self.max_num_hands,
            min_hand_detection_confidence=self.min_detection_confidence,
            min_hand_presence_confidence=self.min_tracking_confidence,
            min_tracking_confidence=self.min_tracking_confidence,
        )

        self.landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)

    def process(
        self, frame: np.ndarray
    ) -> Tuple[bool, List[np.ndarray], Optional[Any]]:
        """
        Process a BGR frame array and extract pixel-coordinate hand landmarks for all detected hands.

        :param frame: BGR image numpy array of shape (H, W, 3).
        :return: Tuple of (detected: bool, list of np.ndarray shape (21, 2) per hand, raw_result).
        """
        if frame is None or frame.size == 0:
            return False, [], None

        h, w = frame.shape[:2]
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        results = self.landmarker.detect(mp_image)

        if not results.hand_landmarks or len(results.hand_landmarks) == 0:
            return False, [], None

        all_hands_pixel: List[np.ndarray] = []

        for hand_landmarks in results.hand_landmarks:
            landmarks_pixel = np.zeros((21, 2), dtype=np.int32)
            for idx, lm in enumerate(hand_landmarks):
                cx = int(np.clip(lm.x * w, 0, w - 1))
                cy = int(np.clip(lm.y * h, 0, h - 1))
                landmarks_pixel[idx] = [cx, cy]
            all_hands_pixel.append(landmarks_pixel)

        return True, all_hands_pixel, results

    def draw_landmarks(
        self, frame: np.ndarray, landmarks_input: Any
    ) -> np.ndarray:
        """
        Render skeletal joints and bone connections for one or multiple hands.

        :param frame: BGR image array to draw upon.
        :param landmarks_input: A single (21, 2) np.ndarray or a List[np.ndarray] of hands.
        :return: Modified frame with skeleton(s) rendered.
        """
        if frame is None or landmarks_input is None:
            return frame

        # Normalize input to list of (21, 2) arrays
        if isinstance(landmarks_input, np.ndarray):
            if landmarks_input.shape == (21, 2):
                hands_list = [landmarks_input]
            else:
                return frame
        elif isinstance(landmarks_input, (list, tuple)):
            hands_list = [h for h in landmarks_input if isinstance(h, np.ndarray) and h.shape == (21, 2)]
        else:
            return frame

        for landmarks_pixel in hands_list:
            # Draw bone connections
            for conn in self.hand_connections:
                start_idx = conn.start
                end_idx = conn.end
                pt1 = tuple(landmarks_pixel[start_idx])
                pt2 = tuple(landmarks_pixel[end_idx])
                cv2.line(
                    frame,
                    pt1,
                    pt2,
                    self.connection_color,
                    self.connection_thickness,
                    cv2.LINE_AA,
                )

            # Draw joint nodes
            for idx, (x, y) in enumerate(landmarks_pixel):
                # Highlight index fingertip (Landmark 8 - Primary virtual pen pointer)
                if idx == 8:
                    cv2.circle(frame, (x, y), self.joint_radius + 4, (0, 255, 255), -1, cv2.LINE_AA)
                    cv2.circle(frame, (x, y), self.joint_radius + 6, self.landmark_color, 2, cv2.LINE_AA)
                else:
                    cv2.circle(frame, (x, y), self.joint_radius, self.landmark_color, -1, cv2.LINE_AA)
                    cv2.circle(frame, (x, y), self.joint_radius, (20, 30, 45), 1, cv2.LINE_AA)

        return frame

    def close(self) -> None:
        """Release MediaPipe HandLandmarker resources."""
        if hasattr(self, "landmarker") and self.landmarker:
            self.landmarker.close()

    def __enter__(self) -> "HandTracker":
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Context manager exit."""
        self.close()
