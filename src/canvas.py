"""
Virtual Canvas module for real-time air-drawing, stroke rendering, and mask blending.
"""

from typing import Tuple, Optional
import cv2
import numpy as np

from .config import CANVAS_CONFIG


class VirtualCanvas:
    """
    Manages a virtual drawing canvas overlay with continuous line interpolation and mask blending.
    """

    def __init__(
        self,
        width: int,
        height: int,
        pen_color: Tuple[int, int, int] = CANVAS_CONFIG["pen_color"],
        pen_thickness: int = CANVAS_CONFIG["pen_thickness"],
        smoothing_alpha: float = CANVAS_CONFIG["smoothing_alpha"],
        max_missing_frames: int = CANVAS_CONFIG["max_missing_frames"],
    ) -> None:
        """
        Initialize blank virtual canvas.

        :param width: Canvas width matching camera resolution.
        :param height: Canvas height matching camera resolution.
        :param pen_color: BGR ink color tuple.
        :param pen_thickness: Ink stroke line thickness in pixels.
        :param smoothing_alpha: EMA coordinate smoothing factor (0.0 < alpha <= 1.0).
        :param max_missing_frames: Number of dropped frames to tolerate before breaking stroke.
        """
        self.width = width
        self.height = height
        self.pen_color = pen_color
        self.pen_thickness = pen_thickness
        self.smoothing_alpha = max(0.01, min(1.0, smoothing_alpha))
        self.max_missing_frames = max(0, max_missing_frames)

        self.canvas: np.ndarray = np.zeros((height, width, 3), dtype=np.uint8)
        self.prev_point: Optional[Tuple[int, int]] = None
        self.missing_frame_count: int = 0

    def draw_stroke(
        self, curr_point: Optional[Tuple[int, int]], is_drawing: bool
    ) -> None:
        """
        Render continuous line stroke with EMA position smoothing and frame loss tolerance.

        :param curr_point: (x, y) tuple of index fingertip pixel coordinates or None.
        :param is_drawing: True if FSM is in DRAWING state.
        """
        if not is_drawing:
            self.prev_point = None
            self.missing_frame_count = 0
            return

        # Frame dropped while still in DRAWING state
        if curr_point is None:
            self.missing_frame_count += 1
            if self.missing_frame_count > self.max_missing_frames:
                self.prev_point = None
            return

        # Hand detected in DRAWING state
        self.missing_frame_count = 0
        cx, cy = curr_point
        cx = int(np.clip(cx, 0, self.width - 1))
        cy = int(np.clip(cy, 0, self.height - 1))

        if self.prev_point is not None:
            # Exponential Moving Average (EMA) coordinate smoothing to eliminate jitter
            prev_x, prev_y = self.prev_point
            sx = int(round(self.smoothing_alpha * cx + (1.0 - self.smoothing_alpha) * prev_x))
            sy = int(round(self.smoothing_alpha * cy + (1.0 - self.smoothing_alpha) * prev_y))
            smoothed_point = (sx, sy)

            # Connect previous point to smoothed point with antialiased line
            cv2.line(
                self.canvas,
                self.prev_point,
                smoothed_point,
                self.pen_color,
                self.pen_thickness,
                cv2.LINE_AA,
            )
            self.prev_point = smoothed_point
        else:
            smoothed_point = (cx, cy)
            # Draw initial touch point
            cv2.circle(
                self.canvas,
                smoothed_point,
                self.pen_thickness // 2,
                self.pen_color,
                -1,
                cv2.LINE_AA,
            )
            self.prev_point = smoothed_point

    def erase_at(
        self,
        center_point: Optional[Tuple[int, int]],
        radius: int = CANVAS_CONFIG["eraser_radius"],
    ) -> None:
        """
        Erase drawn canvas ink within a circular radius around palm center.

        :param center_point: (x, y) tuple of palm center coordinates.
        :param radius: Eraser radius in pixels.
        """
        if center_point is None:
            return

        cx, cy = center_point
        cx = int(np.clip(cx, 0, self.width - 1))
        cy = int(np.clip(cy, 0, self.height - 1))

        # Black out canvas ink inside eraser circle
        cv2.circle(self.canvas, (cx, cy), radius, (0, 0, 0), -1)

    def draw_eraser_overlay(
        self,
        frame: np.ndarray,
        center_point: Optional[Tuple[int, int]],
        radius: int = CANVAS_CONFIG["eraser_radius"],
        color: Tuple[int, int, int] = (80, 180, 255),
    ) -> np.ndarray:
        """
        Render a visual eraser circle indicator onto video frame.

        :param frame: Live BGR camera frame.
        :param center_point: (x, y) tuple of palm center coordinates.
        :param radius: Eraser radius in pixels.
        :param color: BGR indicator color tuple.
        :return: Modified frame with eraser ring rendered.
        """
        if frame is None or center_point is None:
            return frame

        cx, cy = center_point
        # Outer ring and center marker
        cv2.circle(frame, (cx, cy), radius, color, 2, cv2.LINE_AA)
        cv2.circle(frame, (cx, cy), 4, color, -1, cv2.LINE_AA)

        return frame

    def blend(self, frame: np.ndarray) -> np.ndarray:
        """
        Overlay virtual canvas ink onto live video frame array seamlessly.

        :param frame: Live BGR camera frame (H, W, 3).
        :return: Blended frame with canvas ink rendered.
        """
        if frame is None or self.is_empty():
            return frame

        # Create binary mask of drawn ink
        gray_canvas = cv2.cvtColor(self.canvas, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray_canvas, 1, 255, cv2.THRESH_BINARY)
        inv_mask = cv2.bitwise_not(mask)

        # Composite video frame and canvas ink
        frame_bg = cv2.bitwise_and(frame, frame, mask=inv_mask)
        canvas_fg = cv2.bitwise_and(self.canvas, self.canvas, mask=mask)

        return cv2.add(frame_bg, canvas_fg)

    def clear(self) -> None:
        """Wipe canvas back to blank black array."""
        self.canvas.fill(0)
        self.prev_point = None

    def is_empty(self) -> bool:
        """Check if canvas contains no drawn ink."""
        return bool(np.count_nonzero(self.canvas) == 0)

    def get_canvas(self) -> np.ndarray:
        """Get copy of current canvas matrix."""
        return self.canvas.copy()
