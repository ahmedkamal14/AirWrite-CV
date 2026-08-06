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
    "window_name": "AirWrite CV - Camera Pipeline (Sprint 1)",
    "fps_position": (20, 45),
    "fps_font_scale": 0.8,
    "fps_color": (84, 214, 140),  # Mint Green BGR
    "fps_bg_color": (18, 26, 43),   # Dark Panel BGR
    "fps_thickness": 2,
    "exit_keys": (ord("q"), ord("Q"), 27),  # 'q', 'Q', or ESC
}
