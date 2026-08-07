"""
Unit tests for CharacterPreprocessor module.
"""

import unittest
import cv2
import numpy as np

from src.preprocessor import CharacterPreprocessor
from src.config import PREPROCESSOR_CONFIG


class TestCharacterPreprocessor(unittest.TestCase):
    """Test suite for CharacterPreprocessor class."""

    def test_preprocessor_initialization(self):
        """Verify default parameters for CharacterPreprocessor."""
        preprocessor = CharacterPreprocessor()
        self.assertEqual(preprocessor.margin_padding, 0.15)
        self.assertEqual(preprocessor.inner_size, (20, 20))
        self.assertEqual(preprocessor.target_size, (28, 28))
        self.assertEqual(preprocessor.min_stroke_area, 20)

    def test_process_empty_canvas(self):
        """Verify fallback (None, None, None) for empty/black canvas."""
        preprocessor = CharacterPreprocessor()

        # Test None canvas
        img, tensor, bbox = preprocessor.process(None)
        self.assertIsNone(img)
        self.assertIsNone(tensor)
        self.assertIsNone(bbox)

        # Test black array canvas
        black_canvas = np.zeros((480, 640, 3), dtype=np.uint8)
        img, tensor, bbox = preprocessor.process(black_canvas)
        self.assertIsNone(img)
        self.assertIsNone(tensor)
        self.assertIsNone(bbox)

    def test_process_valid_stroke(self):
        """Verify bounding box extraction, aspect-ratio scaling, 28x28 centering, and tensor normalization."""
        preprocessor = CharacterPreprocessor()
        canvas = np.zeros((480, 640, 3), dtype=np.uint8)

        # Draw a synthetic white letter stroke 'I' (vertical line from (200, 100) to (200, 300))
        cv2.line(canvas, (200, 100), (200, 300), (255, 255, 255), 10)

        img_28x28, tensor, bbox = preprocessor.process(canvas)

        self.assertIsNotNone(img_28x28)
        self.assertIsNotNone(tensor)
        self.assertIsNotNone(bbox)

        # Check shapes and types
        self.assertEqual(img_28x28.shape, (28, 28))
        self.assertEqual(img_28x28.dtype, np.uint8)
        self.assertEqual(tensor.shape, (1, 1, 28, 28))
        self.assertEqual(tensor.dtype, np.float32)

        # Check normalization bounds [0.0, 1.0]
        self.assertGreaterEqual(tensor.min(), 0.0)
        self.assertLessEqual(tensor.max(), 1.0)
        self.assertGreater(tensor.max(), 0.0)

        # Check bbox structure (x, y, w, h)
        bx, by, bw, bh = bbox
        self.assertGreaterEqual(bx, 0)
        self.assertGreaterEqual(by, 0)
        self.assertGreater(bw, 0)
        self.assertGreater(bh, 0)

    def test_process_noise_area_filter(self):
        """Verify strokes smaller than min_stroke_area are ignored as noise."""
        preprocessor = CharacterPreprocessor(min_stroke_area=100)
        canvas = np.zeros((480, 640, 3), dtype=np.uint8)

        # Draw a tiny 2x2 dot noise stroke
        cv2.rectangle(canvas, (100, 100), (102, 102), (255, 255, 255), -1)

        img, tensor, bbox = preprocessor.process(canvas)
        self.assertIsNone(img)
        self.assertIsNone(tensor)
        self.assertIsNone(bbox)

    def test_draw_preview_hud(self):
        """Verify draw_preview_hud renders bounding box and upscale thumbnail panel."""
        preprocessor = CharacterPreprocessor()
        dummy_frame = np.full((480, 640, 3), 40, dtype=np.uint8)
        frame_input = dummy_frame.copy()
        dummy_img = np.zeros((28, 28), dtype=np.uint8)
        cv2.circle(dummy_img, (14, 14), 8, 255, -1)
        dummy_bbox = (100, 100, 50, 80)

        frame_out = preprocessor.draw_preview_hud(frame_input, dummy_img, dummy_bbox)
        self.assertEqual(frame_out.shape, (480, 640, 3))
        self.assertFalse(np.array_equal(frame_out, dummy_frame))


if __name__ == "__main__":
    unittest.main()
