"""
Configuration settings for AirWrite CV project.
"""

from typing import Dict, Any

# Camera Stream Configuration
CAMERA_CONFIG: Dict[str, Any] = {
    "camera_id": 0,
    "frame_width": 1280,
    "frame_height": 720,
    "target_fps": "Uncapped (Maximum Hardware Rate)",
    "flip_horizontal": True,
}

# Display HUD Configuration
DISPLAY_CONFIG: Dict[str, Any] = {
    "window_name": "AirWrite CV - EMNIST Machine Learning Pipeline (Sprint 6)",
    "fps_position": (20, 45),
    "fps_font_scale": 0.8,
    "fps_color": (84, 214, 140),  # Mint Green BGR
    "fps_bg_color": (18, 26, 43),   # Dark Panel BGR
    "fps_thickness": 2,
    "exit_keys": (ord("q"), ord("Q"), 27),  # 'q', 'Q', or ESC
}

# Hand Tracker Configuration
HAND_TRACKER_CONFIG: Dict[str, Any] = {
    "max_num_hands": 1,
    "min_detection_confidence": 0.7,
    "min_tracking_confidence": 0.7,
    "landmark_color": (84, 214, 140),     # Mint Green (BGR)
    "connection_color": (255, 180, 80),   # Soft Cyan/Blue (BGR)
    "joint_radius": 4,
    "connection_thickness": 2,
}

# Gesture Recognition Configuration
GESTURE_CONFIG: Dict[str, Any] = {
    "debounce_frames": 3,
    "state_colors": {
        "IDLE": (150, 160, 175),       # Slate Muted (BGR)
        "DRAWING": (84, 214, 140),     # Bright Mint Green (BGR)
        "FINISHED": (80, 180, 255),    # Vibrant Cyan/Orange (BGR)
        "ERASING": (255, 180, 80),     # Soft Cyan/Blue (BGR)
    },
}

# Virtual Canvas Configuration
CANVAS_CONFIG: Dict[str, Any] = {
    "pen_color": (255, 255, 255),        # Bright White (BGR)
    "pen_thickness": 8,
    "eraser_radius": 50,                 # Palm Eraser Circle Radius (px)
    "smoothing_alpha": 0.55,             # EMA Coordinate Smoothing Factor (0.0 < alpha <= 1.0)
    "max_missing_frames": 4,             # Max dropped frame grace period during DRAWING state
    "clear_keys": (ord("c"), ord("C"), 32),  # 'c', 'C', or SPACE
}

# Character Preprocessor Configuration
PREPROCESSOR_CONFIG: Dict[str, Any] = {
    "margin_padding": 0.15,               # 15% bounding box margin
    "inner_size": (20, 20),               # Aspect-ratio scaled inner dimensions
    "target_size": (28, 28),              # EMNIST target matrix dimensions
    "min_stroke_area": 20,                # Minimum stroke pixel area threshold
}

# Machine Learning Model Configuration
EMNIST_CLASSES = [
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M",
    "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z",
    "a", "b", "d", "e", "f", "g", "h", "n", "q", "r", "t"
]

MODEL_CONFIG: Dict[str, Any] = {
    "num_classes": 47,
    "input_channels": 1,
    "input_size": (28, 28),
    "classes": EMNIST_CLASSES,
    "onnx_model_path": "models/emnist_cnn.onnx",
    "pth_model_path": "models/emnist_cnn.pth",
}
