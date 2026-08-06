"""
Unit tests for CameraStream class using unittest and unittest.mock.
Ensures tests run deterministically in headless environments.
"""

import unittest
from unittest.mock import MagicMock, patch
import numpy as np

from src.camera import CameraStream
from src.config import CAMERA_CONFIG


class TestCameraStream(unittest.TestCase):
    """Test suite for CameraStream class."""

    def test_default_initialization(self):
        """Verify CameraStream default parameter assignments."""
        stream = CameraStream()
        self.assertEqual(stream.camera_id, CAMERA_CONFIG["camera_id"])
        self.assertEqual(stream.width, CAMERA_CONFIG["frame_width"])
        self.assertEqual(stream.height, CAMERA_CONFIG["frame_height"])
        self.assertTrue(stream.flip_horizontal)
        self.assertEqual(stream.fps, 0.0)

    @patch("src.camera.cv2.VideoCapture")
    def test_context_manager_and_read(self, mock_videocapture_cls):
        """Test video stream context manager lifecycle and frame capture."""
        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = True

        # Dummy synthetic frame 720x1280x3
        dummy_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        # Put an asymmetrical marker to test horizontal flip
        dummy_frame[100:150, 100:150] = 255
        mock_cap.read.return_value = (True, dummy_frame)

        mock_videocapture_cls.return_value = mock_cap

        with CameraStream(camera_id=0, flip_horizontal=True) as stream:
            self.assertTrue(mock_cap.set.called)

            ret, frame = stream.read()
            self.assertTrue(ret)
            self.assertIsNotNone(frame)
            self.assertEqual(frame.shape, (720, 1280, 3))

            # Verify horizontal flip occurred: marker moved from x=[100:150] to x=[1130:1180]
            self.assertEqual(frame[100, 100, 0], 0)
            self.assertEqual(frame[100, 1280 - 100 - 1, 0], 255)

            # Read a second frame to test FPS calculation
            ret2, frame2 = stream.read()
            self.assertTrue(ret2)
            self.assertGreater(stream.fps, 0.0)

        # Verify stream release on exit
        mock_cap.release.assert_called_once()

    @patch("src.camera.cv2.VideoCapture")
    def test_camera_failed_to_open_raises_error(self, mock_videocapture_cls):
        """Verify RuntimeError is raised if camera device cannot be opened."""
        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = False
        mock_videocapture_cls.return_value = mock_cap

        stream = CameraStream(camera_id=99)
        with self.assertRaises(RuntimeError):
            stream.start()

    def test_fps_overlay_rendering(self):
        """Verify FPS overlay drawing modifies frame image without changing dimensions."""
        stream = CameraStream()
        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        output_frame = stream.draw_fps_overlay(dummy_frame, fps_val=60.0)

        self.assertEqual(output_frame.shape, (480, 640, 3))
        # Ensure pixels were altered by overlay drawing
        self.assertGreater(np.sum(output_frame), 0)


if __name__ == "__main__":
    unittest.main()
