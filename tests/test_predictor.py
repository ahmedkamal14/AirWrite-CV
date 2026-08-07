"""
Unit tests for CharacterPredictor using ONNX Runtime.
"""

import unittest
from unittest.mock import MagicMock, patch
import numpy as np

from src.predictor import CharacterPredictor, softmax


class TestCharacterPredictor(unittest.TestCase):

    def test_softmax(self):
        """Test softmax function logic."""
        logits = np.array([[1.0, 2.0, 3.0]])
        probs = softmax(logits)
        
        # Probabilities should sum to 1
        self.assertAlmostEqual(np.sum(probs), 1.0)
        # Higher logit should have higher probability
        self.assertTrue(probs[0][2] > probs[0][1] > probs[0][0])
        # Expected values approximately
        expected = np.array([[0.09003057, 0.24472847, 0.66524096]])
        np.testing.assert_allclose(probs, expected, rtol=1e-5)

    @patch('src.predictor.ort.InferenceSession')
    def test_predict_success(self, mock_ort_session):
        """Test prediction pipeline with mocked ONNX session."""
        # Setup mock session
        mock_session_instance = MagicMock()
        mock_ort_session.return_value = mock_session_instance
        
        # Mock get_inputs
        mock_input = MagicMock()
        mock_input.name = "input_tensor"
        mock_session_instance.get_inputs.return_value = [mock_input]
        
        # Mock run to return logits for 47 classes
        # Let's make index 10 (class 'A') have the highest logit
        mock_logits = np.zeros((1, 47), dtype=np.float32)
        mock_logits[0, 10] = 10.0 # Highest
        mock_logits[0, 11] = 2.0 # 2nd highest
        mock_logits[0, 12] = 1.0 # 3rd highest
        
        mock_session_instance.run.return_value = [mock_logits]
        
        # Initialize Predictor
        predictor = CharacterPredictor(model_path="dummy.onnx")
        
        # Verify classes loaded
        self.assertEqual(len(predictor.classes), 47)
        self.assertEqual(predictor.classes[10], 'A')
        
        # Run prediction
        dummy_tensor = np.zeros((1, 1, 28, 28), dtype=np.float32)
        top_char, top_conf, top3_list = predictor.predict(dummy_tensor)
        
        # Assertions
        self.assertEqual(top_char, 'A')
        self.assertTrue(top_conf > 0.9)  # Softmax of 5.0 vs 2.0 vs 0.0s is very high
        self.assertEqual(len(top3_list), 3)
        self.assertEqual(top3_list[0][0], 'A')
        self.assertEqual(top3_list[1][0], 'B') # Index 11 is 'B'
        self.assertEqual(top3_list[2][0], 'C') # Index 12 is 'C'

    @patch('src.predictor.ort.InferenceSession')
    def test_predict_model_not_loaded(self, mock_ort_session):
        """Test prediction when model fails to load."""
        mock_ort_session.side_effect = Exception("Model not found")
        
        # Initialize Predictor
        predictor = CharacterPredictor(model_path="dummy.onnx")
        
        # Assert session is None
        self.assertIsNone(predictor.session)
        
        # Run prediction
        dummy_tensor = np.zeros((1, 1, 28, 28), dtype=np.float32)
        top_char, top_conf, top3_list = predictor.predict(dummy_tensor)
        
        # Assertions
        self.assertIsNone(top_char)
        self.assertEqual(top_conf, 0.0)
        self.assertEqual(top3_list, [])

    def test_predict_none_tensor(self):
        """Test prediction with None tensor."""
        # We don't even need to mock session if we pass None, but just in case, we won't throw error
        predictor = CharacterPredictor(model_path="dummy.onnx")
        predictor.session = MagicMock() # bypass load fail
        
        top_char, top_conf, top3_list = predictor.predict(None)
        
        self.assertIsNone(top_char)
        self.assertEqual(top_conf, 0.0)
        self.assertEqual(top3_list, [])


if __name__ == '__main__':
    unittest.main()
