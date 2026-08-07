"""
Real-time Character Predictor using ONNX Runtime for AirWrite CV.
"""

from typing import Tuple, List, Optional
import numpy as np
import onnxruntime as ort

from .config import MODEL_CONFIG


def softmax(x: np.ndarray) -> np.ndarray:
    """Compute softmax values for each sets of scores in x."""
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum(axis=1, keepdims=True)


class CharacterPredictor:
    """
    Inference wrapper for EMNIST CNN ONNX model using ONNX Runtime CPU.
    """

    def __init__(self, model_path: str = MODEL_CONFIG["onnx_model_path"]) -> None:
        """
        Initialize ONNX Runtime session.

        :param model_path: Path to the .onnx model file.
        """
        self.classes = MODEL_CONFIG["classes"]
        
        # Load ONNX model into inference session
        try:
            available_providers = ort.get_available_providers()
            providers = []
            if "CUDAExecutionProvider" in available_providers:
                print("[INFO] ONNX Runtime: CUDA GPU Execution Provider found! Enabling GPU acceleration.")
                providers.append("CUDAExecutionProvider")
            else:
                print("[INFO] ONNX Runtime: CUDA GPU not found. Falling back to CPU Execution Provider.")
            providers.append("CPUExecutionProvider")
            
            # Suppress verbose errors and warnings about missing CUDA DLLs
            options = ort.SessionOptions()
            options.log_severity_level = 4  # 4 = Fatal only
            
            self.session = ort.InferenceSession(model_path, sess_options=options, providers=providers)
            self.input_name = self.session.get_inputs()[0].name
        except Exception as e:
            print(f"[ERROR] Failed to load ONNX model from {model_path}: {e}")
            self.session = None

    def predict(self, tensor: np.ndarray) -> Tuple[Optional[str], float, List[Tuple[str, float]]]:
        """
        Run inference on preprocessed 28x28 character tensor.

        :param tensor: float32 numpy array of shape (1, 1, 28, 28) normalized to [0.0, 1.0].
        :return: (top_char, top_conf, top3_list)
        """
        if self.session is None or tensor is None:
            return None, 0.0, []

        # Run ONNX inference
        raw_logits = self.session.run(None, {self.input_name: tensor})[0]

        # Apply softmax to get probabilities
        probs = softmax(raw_logits)[0]

        # Get Top 3 predictions
        top3_indices = np.argsort(probs)[-3:][::-1]
        
        top3_list = [(self.classes[idx], float(probs[idx])) for idx in top3_indices]
        
        top_char = top3_list[0][0]
        top_conf = top3_list[0][1]

        return top_char, top_conf, top3_list
