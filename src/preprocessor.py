"""
Character Preprocessing and Segmentation module for AirWrite CV.
Extracts bounding boxes, scales while preserving aspect ratio, centers inside
a 28x28 EMNIST matrix, and creates normalized (1, 1, 28, 28) float32 tensors.

Multi-Character Segmentation Strategy:
1. Temporal Character-by-Character Recognition (Primary for Game Modes):
   Process 1 character per stroke sequence (FINISHED trigger), append to active word buffer, auto-clear canvas.
2. Spatial Left-to-Right Sorting (Multi-Letter Canvas):
   Extract separate contour bounding boxes, merge sub-stroke components within close proximity (gap < 30px),
   and sort left-to-right (bbox_1 -> bbox_2 -> ...).
"""

from typing import Tuple, Optional, List
import cv2
import numpy as np

from .config import PREPROCESSOR_CONFIG, DISPLAY_CONFIG


class CharacterPreprocessor:
    """
    Strokes bounding box segmenter and EMNIST-format character tensor generator.
    """

    def __init__(
        self,
        margin_padding: float = PREPROCESSOR_CONFIG["margin_padding"],
        inner_size: Tuple[int, int] = PREPROCESSOR_CONFIG["inner_size"],
        target_size: Tuple[int, int] = PREPROCESSOR_CONFIG["target_size"],
        min_stroke_area: int = PREPROCESSOR_CONFIG["min_stroke_area"],
    ) -> None:
        """
        Initialize preprocessor configuration parameters.

        :param margin_padding: Fractional padding margin around stroke bounding box.
        :param inner_size: Inner stroke dimensions (W, H) before centering (default: 20x20).
        :param target_size: EMNIST target matrix dimensions (W, H) (default: 28x28).
        :param min_stroke_area: Minimum pixel area to consider as a valid character stroke.
        """
        self.margin_padding = margin_padding
        self.inner_size = inner_size
        self.target_size = target_size
        self.min_stroke_area = min_stroke_area

    def process(
        self, canvas: np.ndarray
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[Tuple[int, int, int, int]]]:
        """
        Segment drawn canvas strokes into a 28x28 uint8 image and normalized float32 tensor.

        :param canvas: BGR or grayscale canvas matrix.
        :return: Tuple (img_28x28_uint8, tensor_1x1x28x28_float32, bbox_x_y_w_h) or (None, None, None).
        """
        if canvas is None or np.count_nonzero(canvas) == 0:
            return None, None, None

        # Convert to grayscale binary mask if needed
        if len(canvas.shape) == 3 and canvas.shape[2] == 3:
            gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        else:
            gray = canvas.copy()

        _, binary = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)

        # Find external contours of white ink strokes
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None, None, None

        # Combine all stroke contours into a tight bounding box
        all_pts = np.vstack(contours)
        x, y, w, h = cv2.boundingRect(all_pts)

        if w * h < self.min_stroke_area or w < 2 or h < 2:
            return None, None, None

        # Calculate 15% expanded padding margin
        pad_w = int(w * self.margin_padding)
        pad_h = int(h * self.margin_padding)
        pad = max(pad_w, pad_h, 2)

        img_h, img_w = binary.shape[:2]
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(img_w, x + w + pad)
        y2 = min(img_h, y + h + pad)

        crop = binary[y1:y2, x1:x2]
        crop_h, crop_w = crop.shape[:2]

        if crop_h == 0 or crop_w == 0:
            return None, None, None

        # Resize crop into inner_size (20x20) while preserving aspect ratio
        target_w, target_h = self.inner_size
        aspect_ratio = crop_w / float(crop_h)

        if crop_w >= crop_h:
            new_w = target_w
            new_h = max(1, int(round(target_w / aspect_ratio)))
        else:
            new_h = target_h
            new_w = max(1, int(round(target_h * aspect_ratio)))

        resized_crop = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_AREA)

        # Center resized crop inside target_size (28x28) black matrix
        target_matrix_h, target_matrix_w = self.target_size[1], self.target_size[0]
        img_28x28 = np.zeros((target_matrix_h, target_matrix_w), dtype=np.uint8)

        start_x = (target_matrix_w - new_w) // 2
        start_y = (target_matrix_h - new_h) // 2

        img_28x28[start_y : start_y + new_h, start_x : start_x + new_w] = resized_crop

        # Normalize uint8 [0, 255] to float32 [0.0, 1.0] tensor with shape (1, 1, 28, 28)
        tensor = (img_28x28.astype(np.float32) / 255.0)[np.newaxis, np.newaxis, :, :]

        bbox = (x1, y1, x2 - x1, y2 - y1)
        return img_28x28, tensor, bbox

    def draw_preview_hud(
        self,
        frame: np.ndarray,
        char_img_28x28: Optional[np.ndarray],
        bbox: Optional[Tuple[int, int, int, int]],
        title: str = "Processed Stroke (28x28)",
    ) -> np.ndarray:
        """
        Render stroke bounding box on frame and upscale 28x28 character preview panel in HUD.

        :param frame: Live BGR camera frame.
        :param char_img_28x28: (28, 28) uint8 array or None.
        :param bbox: (x, y, w, h) bounding box tuple or None.
        :param title: Header string for preview panel.
        :return: Frame with HUD preview rendered.
        """
        if frame is None:
            return frame

        # Render bounding box around drawn stroke
        if bbox is not None:
            bx, by, bw, bh = bbox
            cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (84, 214, 140), 2)
            cv2.putText(
                frame,
                f"Crop: {bw}x{bh}",
                (bx, max(20, by - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (84, 214, 140),
                1,
                cv2.LINE_AA,
            )

        # Render top-right HUD preview thumbnail panel
        if char_img_28x28 is not None:
            frame_h, frame_w = frame.shape[:2]
            thumb_size = 112  # 4x upscale of 28x28
            margin = 20

            # Upscale 28x28 to 112x112 BGR preview
            upscaled = cv2.resize(char_img_28x28, (thumb_size, thumb_size), interpolation=cv2.INTER_NEAREST)
            bgr_thumb = cv2.cvtColor(upscaled, cv2.COLOR_GRAY2BGR)

            px2 = frame_w - margin
            px1 = px2 - thumb_size
            py1 = margin + 30
            py2 = py1 + thumb_size

            # Panel background pill
            bg_y1 = margin
            bg_y2 = py2 + 10
            bg_x1 = px1 - 10
            bg_x2 = px2 + 10

            cv2.rectangle(frame, (bg_x1, bg_y1), (bg_x2, bg_y2), (18, 26, 43), -1)
            cv2.rectangle(frame, (bg_x1, bg_y1), (bg_x2, bg_y2), (40, 55, 80), 2)

            cv2.putText(
                frame,
                title,
                (bg_x1 + 8, bg_y1 + 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (80, 180, 255),
                1,
                cv2.LINE_AA,
            )

            # Insert thumbnail and add inner border
            frame[py1:py2, px1:px2] = bgr_thumb
            cv2.rectangle(frame, (px1, py1), (px2, py2), (84, 214, 140), 1)

        return frame
