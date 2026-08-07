"""
Unit tests for SimpleCharCNN model architecture and EMNIST dataset utilities.
"""

import unittest
from PIL import Image
import torch

from src.model import SimpleCharCNN
from src.dataset import fix_emnist_orientation
from src.config import MODEL_CONFIG, EMNIST_CLASSES


class TestModelArchitecture(unittest.TestCase):
    """Test suite for SimpleCharCNN and dataset orientation utils."""

    def test_model_forward_pass(self):
        """Verify SimpleCharCNN forward pass produces (batch_size, 47) logit tensor."""
        model = SimpleCharCNN(num_classes=47)
        model.eval()

        dummy_input = torch.randn(4, 1, 28, 28, dtype=torch.float32)
        with torch.no_grad():
            output = model(dummy_input)

        self.assertEqual(output.shape, (4, 47))

    def test_emnist_orientation_fix(self):
        """Verify fix_emnist_orientation function transforms PIL images cleanly."""
        dummy_img = Image.new("L", (28, 28), color=128)
        transformed = fix_emnist_orientation(dummy_img)

        self.assertIsInstance(transformed, Image.Image)
        self.assertEqual(transformed.size, (28, 28))

    def test_model_config_consistency(self):
        """Verify configuration parameters match EMNIST 47-class dataset specifications."""
        self.assertEqual(len(EMNIST_CLASSES), 47)
        self.assertEqual(MODEL_CONFIG["num_classes"], 47)
        self.assertEqual(MODEL_CONFIG["input_size"], (28, 28))


if __name__ == "__main__":
    unittest.main()
