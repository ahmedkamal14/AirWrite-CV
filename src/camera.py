"""
CameraStream module for video capture, frame transformation, and FPS tracking.
"""

import time
from typing import Optional, Tuple
import cv2
import numpy as np

from .config import CAMERA_CONFIG, DISPLAY_CONFIG


class CameraStream:
    """
    Modular wrapper around OpenCV VideoCapture providing context manager support,
    horizontal frame mirroring, frame rate calculation, and HUD overlay rendering.
    """

    def __init__(
        self,
        camera_id: int = CAMERA_CONFIG["camera_id"],
        width: int = CAMERA_CONFIG["frame_width"],
        height: int = CAMERA_CONFIG["frame_height"],
        flip_horizontal: bool = CAMERA_CONFIG["flip_horizontal"],
        smoothing_alpha: float = 0.1,
    ) -> None:
        """
        Initialize camera stream configurations.

        :param camera_id: Device index for video capture.
        :param width: Target frame resolution width.
        :param height: Target frame resolution height.
        :param flip_horizontal: If True, horizontally flips frames (mirror effect).
        :param smoothing_alpha: Smoothing factor for Exponential Moving Average FPS.
        """
        self.camera_id = camera_id
        self.width = width
        self.height = height
        self.flip_horizontal = flip_horizontal
        self.smoothing_alpha = smoothing_alpha

        self.cap: Optional[cv2.VideoCapture] = None
        self._prev_time: float = 0.0
        self._fps: float = 0.0
        self._frame_count: int = 0

    def start(self) -> "CameraStream":
        """Open camera stream and set resolution properties."""
        if self.cap is not None and self.cap.isOpened():
            return self

        self.cap = cv2.VideoCapture(self.camera_id)
        if not self.cap.isOpened():
            raise RuntimeError(
                f"Failed to open video capture device with ID {self.camera_id}. "
                "Ensure webcam is connected and not in use by another app."
            )

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.cap.set(cv2.CAP_PROP_FPS, 60)  # Request 60+ FPS high-rate stream if supported by camera
        self._prev_time = time.perf_counter()
        self._fps = 0.0
        self._frame_count = 0
        return self

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Read next frame from capture stream, apply transformations, and update FPS metrics.

        :return: Tuple (ret, frame) where ret indicates success and frame is transformed image array.
        """
        if self.cap is None or not self.cap.isOpened():
            return False, None

        ret, frame = self.cap.read()
        if not ret or frame is None:
            return False, None

        h, w = frame.shape[:2]
        if w != self.width or h != self.height:
            frame = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_LINEAR)

        if self.flip_horizontal:
            frame = cv2.flip(frame, 1)

        self._update_fps()
        return True, frame

    def _update_fps(self) -> None:
        """Calculate smoothed FPS using high-precision performance counter."""
        current_time = time.perf_counter()
        delta = current_time - self._prev_time
        self._prev_time = current_time
        self._frame_count += 1

        if delta > 0:
            instantaneous_fps = 1.0 / delta
            if self._fps == 0.0:
                self._fps = instantaneous_fps
            else:
                self._fps = (self.smoothing_alpha * instantaneous_fps) + (
                    (1.0 - self.smoothing_alpha) * self._fps
                )

    @property
    def fps(self) -> float:
        """Get current smoothed frame rate."""
        return self._fps

    def draw_fps_overlay(
        self,
        frame: np.ndarray,
        fps_val: Optional[float] = None,
        status_text: Optional[str] = None,
        status_color: Optional[Tuple[int, int, int]] = None,
    ) -> np.ndarray:
        """
        Render a modern, high-visibility FPS and status badge onto frame array.

        :param frame: BGR image array.
        :param fps_val: Optional custom FPS value to render (defaults to calculated FPS).
        :param status_text: Optional status string (e.g. "State: DRAWING").
        :param status_color: Optional BGR color for status text/border.
        :return: Modified frame with overlay rendered.
        """
        if frame is None:
            return frame

        display_fps = self.fps if fps_val is None else fps_val
        fps_text = f"FPS: {int(round(display_fps))}"
        if status_text:
            fps_text += f" | {status_text}"

        pos_x, pos_y = DISPLAY_CONFIG["fps_position"]
        font_scale = DISPLAY_CONFIG["fps_font_scale"]
        thickness = DISPLAY_CONFIG["fps_thickness"]
        text_color = status_color if status_color is not None else DISPLAY_CONFIG["fps_color"]
        bg_color = DISPLAY_CONFIG["fps_bg_color"]

        font = cv2.FONT_HERSHEY_SIMPLEX
        (text_w, text_h), baseline = cv2.getTextSize(fps_text, font, font_scale, thickness)

        # Draw dark background pill
        pad = 8
        rect_x1 = max(0, pos_x - pad)
        rect_y1 = max(0, pos_y - text_h - pad)
        rect_x2 = pos_x + text_w + pad
        rect_y2 = pos_y + baseline + pad

        border_color = status_color if status_color is not None else (40, 55, 80)
        cv2.rectangle(frame, (rect_x1, rect_y1), (rect_x2, rect_y2), bg_color, -1)
        cv2.rectangle(frame, (rect_x1, rect_y1), (rect_x2, rect_y2), border_color, 2)

        # Render text
        cv2.putText(
            frame,
            fps_text,
            (pos_x, pos_y),
            font,
            font_scale,
            text_color,
            thickness,
            cv2.LINE_AA,
        )

        return frame

    def release(self) -> None:
        """Release underlying VideoCapture device and free resources."""
        if self.cap is not None:
            if self.cap.isOpened():
                self.cap.release()
            self.cap = None

    def stop(self) -> None:
        """Alias for release()."""
        self.release()

    def __enter__(self) -> "CameraStream":
        """Context manager entry."""
        return self.start()

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        """Context manager exit with guaranteed resource release."""
        self.release()
