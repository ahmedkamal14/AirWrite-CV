"""
Unit tests for VirtualCanvas module.
"""

import unittest
import numpy as np

from src.canvas import VirtualCanvas
from src.config import CANVAS_CONFIG


class TestVirtualCanvas(unittest.TestCase):
    """Test suite for VirtualCanvas class."""

    def test_canvas_initialization(self):
        """Verify VirtualCanvas initial parameters and empty matrix state."""
        canvas = VirtualCanvas(width=640, height=480)
        self.assertEqual(canvas.width, 640)
        self.assertEqual(canvas.height, 480)
        self.assertEqual(canvas.canvas.shape, (480, 640, 3))
        self.assertTrue(canvas.is_empty())
        self.assertIsNone(canvas.prev_point)

    def test_draw_stroke_continuous_line(self):
        """Verify continuous line stroke rendering and EMA coordinate smoothing when is_drawing=True."""
        canvas = VirtualCanvas(width=640, height=480, smoothing_alpha=0.55)
        self.assertTrue(canvas.is_empty())

        # Touch point 1
        canvas.draw_stroke(curr_point=(100, 100), is_drawing=True)
        self.assertFalse(canvas.is_empty())
        self.assertEqual(canvas.prev_point, (100, 100))

        # Continuous point 2 with EMA smoothing (0.55 * 200 + 0.45 * 100 = 155)
        canvas.draw_stroke(curr_point=(200, 200), is_drawing=True)
        self.assertEqual(canvas.prev_point, (155, 155))
        self.assertGreater(np.sum(canvas.get_canvas()), 0)

    def test_draw_stroke_discontinuity_resets_prev_point(self):
        """Verify switching is_drawing=False breaks stroke continuity."""
        canvas = VirtualCanvas(width=640, height=480)

        # Draw stroke segment 1
        canvas.draw_stroke(curr_point=(100, 100), is_drawing=True)
        self.assertEqual(canvas.prev_point, (100, 100))

        # Stop drawing (IDLE or FINISHED state)
        canvas.draw_stroke(curr_point=(300, 300), is_drawing=False)
        self.assertIsNone(canvas.prev_point)

        # Resume drawing at new location (400, 400)
        canvas.draw_stroke(curr_point=(400, 400), is_drawing=True)
        self.assertEqual(canvas.prev_point, (400, 400))

    def test_canvas_clear(self):
        """Verify clear() resets canvas matrix back to all zeros."""
        canvas = VirtualCanvas(width=640, height=480)
        canvas.draw_stroke(curr_point=(100, 100), is_drawing=True)
        canvas.draw_stroke(curr_point=(150, 150), is_drawing=True)
        self.assertFalse(canvas.is_empty())

        canvas.clear()
        self.assertTrue(canvas.is_empty())
        self.assertIsNone(canvas.prev_point)
        self.assertEqual(np.sum(canvas.get_canvas()), 0)

    def test_canvas_blend(self):
        """Verify blend() overlays canvas ink onto video frame array."""
        canvas = VirtualCanvas(width=640, height=480, pen_color=(255, 255, 255))
        dummy_frame = np.full((480, 640, 3), 50, dtype=np.uint8)

        # Before drawing: blending empty canvas returns frame as is
        blended_before = canvas.blend(dummy_frame)
        self.assertTrue(np.array_equal(blended_before, dummy_frame))

        # Draw stroke
        canvas.draw_stroke((200, 200), is_drawing=True)
        canvas.draw_stroke((250, 250), is_drawing=True)

        # After drawing: blending alters pixels where ink exists
        blended_after = canvas.blend(dummy_frame)
        self.assertEqual(blended_after.shape, (480, 640, 3))
        self.assertGreater(np.sum(blended_after), np.sum(dummy_frame))

    def test_canvas_erase_at(self):
        """Verify erase_at removes drawn ink inside eraser radius."""
        canvas = VirtualCanvas(width=640, height=480)
        canvas.draw_stroke((200, 200), is_drawing=True)
        canvas.draw_stroke((210, 210), is_drawing=True)
        self.assertFalse(canvas.is_empty())

        # Erase at (200, 200) with radius 50
        canvas.erase_at((200, 200), radius=50)
        self.assertTrue(canvas.is_empty())

    def test_canvas_dropped_frame_grace_period(self):
        """Verify prev_point is preserved during brief dropped frame intervals (max_missing_frames=3)."""
        canvas = VirtualCanvas(width=640, height=480, max_missing_frames=3)
        canvas.draw_stroke((100, 100), is_drawing=True)
        last_pt = canvas.prev_point

        # Drop 2 consecutive frames while still in DRAWING state
        canvas.draw_stroke(None, is_drawing=True)
        canvas.draw_stroke(None, is_drawing=True)
        # Prev point should be remembered during grace period
        self.assertEqual(canvas.prev_point, last_pt)

        # Resume tracking on frame 3
        canvas.draw_stroke((120, 120), is_drawing=True)
        self.assertIsNotNone(canvas.prev_point)

        # Drop 4 frames (exceeds max_missing_frames=3) -> prev_point resets
        for _ in range(4):
            canvas.draw_stroke(None, is_drawing=True)
        self.assertIsNone(canvas.prev_point)


if __name__ == "__main__":
    unittest.main()
