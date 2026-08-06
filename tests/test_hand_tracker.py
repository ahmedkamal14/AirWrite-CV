"""
Unit tests for HandTracker class using unittest and unittest.mock.
"""

import unittest
from unittest.mock import MagicMock, patch
import numpy as np

from src.hand_tracker import HandTracker
from src.config import HAND_TRACKER_CONFIG


class TestHandTracker(unittest.TestCase):
    """Test suite for HandTracker class."""

    @patch("src.hand_tracker.ensure_model_file")
    @patch("src.hand_tracker.mp.tasks.vision.HandLandmarker.create_from_options")
    def test_default_initialization(self, mock_create, mock_ensure):
        """Verify HandTracker default parameter assignments."""
        mock_ensure.return_value = "dummy.task"
        mock_create.return_value = MagicMock()

        tracker = HandTracker()
        self.assertEqual(tracker.max_num_hands, HAND_TRACKER_CONFIG["max_num_hands"])
        self.assertEqual(
            tracker.min_detection_confidence,
            HAND_TRACKER_CONFIG["min_detection_confidence"],
        )
        self.assertEqual(
            tracker.min_tracking_confidence,
            HAND_TRACKER_CONFIG["min_tracking_confidence"],
        )
        tracker.close()

    @patch("src.hand_tracker.ensure_model_file")
    @patch("src.hand_tracker.mp.tasks.vision.HandLandmarker.create_from_options")
    def test_process_no_hand_detected(self, mock_create, mock_ensure):
        """Verify process returns (False, [], None) when no hand is detected."""
        mock_ensure.return_value = "dummy.task"
        mock_landmarker = MagicMock()
        mock_results = MagicMock()
        mock_results.hand_landmarks = []
        mock_landmarker.detect.return_value = mock_results
        mock_create.return_value = mock_landmarker

        tracker = HandTracker()
        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)

        detected, landmarks, raw = tracker.process(dummy_frame)

        self.assertFalse(detected)
        self.assertEqual(landmarks, [])
        self.assertIsNone(raw)
        tracker.close()

    @patch("src.hand_tracker.ensure_model_file")
    @patch("src.hand_tracker.mp.tasks.vision.HandLandmarker.create_from_options")
    def test_process_hand_detected_coordinate_conversion(self, mock_create, mock_ensure):
        """Verify normalized [0.0, 1.0] coordinates are accurately mapped to pixel values."""
        mock_ensure.return_value = "dummy.task"
        mock_landmarker = MagicMock()
        mock_results = MagicMock()

        # Create 21 dummy landmarks with normalized x=0.5, y=0.5
        dummy_landmarks = []
        for _ in range(21):
            lm = MagicMock()
            lm.x = 0.5
            lm.y = 0.5
            dummy_landmarks.append(lm)

        mock_results.hand_landmarks = [dummy_landmarks]
        mock_landmarker.detect.return_value = mock_results
        mock_create.return_value = mock_landmarker

        tracker = HandTracker()
        # Frame size 720 height, 1280 width
        dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)

        detected, all_landmarks, raw = tracker.process(dummy_frame)

        self.assertTrue(detected)
        self.assertEqual(len(all_landmarks), 1)
        landmarks_pixel = all_landmarks[0]
        self.assertEqual(landmarks_pixel.shape, (21, 2))

        # Check coordinate mapping: 0.5 * 1280 = 640, 0.5 * 720 = 360
        self.assertEqual(landmarks_pixel[0, 0], 640)
        self.assertEqual(landmarks_pixel[0, 1], 360)
        tracker.close()

    @patch("src.hand_tracker.ensure_model_file")
    @patch("src.hand_tracker.mp.tasks.vision.HandLandmarker.create_from_options")
    def test_draw_landmarks(self, mock_create, mock_ensure):
        """Verify landmark and connection overlay drawing on frame array."""
        mock_ensure.return_value = "dummy.task"
        mock_create.return_value = MagicMock()

        tracker = HandTracker()
        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)

        # Create dummy landmarks array (21, 2)
        landmarks_pixel = np.array([[100 + i * 10, 100 + i * 5] for i in range(21)], dtype=np.int32)

        output_frame = tracker.draw_landmarks(dummy_frame, landmarks_pixel)

        self.assertEqual(output_frame.shape, (480, 640, 3))
        # Ensure pixels were drawn
        self.assertGreater(np.sum(output_frame), 0)
        tracker.close()

    @patch("src.hand_tracker.ensure_model_file")
    @patch("src.hand_tracker.mp.tasks.vision.HandLandmarker.create_from_options")
    def test_context_manager_close(self, mock_create, mock_ensure):
        """Verify context manager calls close() upon exit."""
        mock_ensure.return_value = "dummy.task"
        mock_landmarker = MagicMock()
        mock_create.return_value = mock_landmarker

        with HandTracker() as tracker:
            self.assertIsNotNone(tracker)

        mock_landmarker.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
