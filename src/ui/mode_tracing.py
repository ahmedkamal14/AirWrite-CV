import random
import math
import numpy as np
from PyQt6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QLabel, QPushButton
from PyQt6.QtCore import Qt, pyqtSignal, QPointF, QTimer
from PyQt6.QtGui import QPainter, QPainterPath, QColor, QPen, QImage, QPolygonF

from src.templates import get_template
from src.predictor import CharacterPredictor
from src.preprocessor import CharacterPreprocessor

class GlassButton(QPushButton):
    """Custom styled QPushButton mimicking Glassmorphism for letters."""
    def __init__(self, text, parent=None):
        super().__init__(text, parent)
        self.setFixedSize(100, 100)
        self.setStyleSheet("""
            QPushButton {
                background-color: rgba(255, 255, 255, 0.05);
                border: 1px solid rgba(255, 255, 255, 0.2);
                border-radius: 15px;
                color: #f8fafc;
                font-size: 32px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: rgba(255, 255, 255, 0.2);
                border: 2px solid #00CEC9;
            }
        """)

class LetterSelectionScreen(QWidget):
    letter_selected = pyqtSignal(str)
    back_requested = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("ModeScreen")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(40, 40, 40, 40)
        
        # Header
        header_layout = QHBoxLayout()
        btn_back = QPushButton("← Back to Menu")
        btn_back.setStyleSheet("""
            QPushButton {
                background: rgba(0,0,0,0.5); color: #94a3b8; font-size: 20px; border: 1px solid rgba(255,255,255,0.2); padding: 10px; border-radius: 5px;
            }
            QPushButton:hover { color: white; background: rgba(255,255,255,0.2); border: 1px solid white; }
        """)
        btn_back.setFixedSize(200, 50)
        btn_back.clicked.connect(self.back_requested.emit)
        
        title = QLabel("Select a Letter to Trace")
        title.setStyleSheet("font-size: 48px; color: white; font-weight: bold;")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        
        header_layout.addWidget(btn_back)
        header_layout.addWidget(title)
        header_layout.addSpacing(200) # Balance header
        
        layout.addLayout(header_layout)
        layout.addSpacing(40)
        
        # Grid of A-Z
        grid = QGridLayout()
        grid.setSpacing(20)
        grid.setAlignment(Qt.AlignmentFlag.AlignCenter)
        
        letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        for i, char in enumerate(letters):
            btn = GlassButton(char)
            btn.clicked.connect(lambda checked, c=char: self.letter_selected.emit(c))
            grid.addWidget(btn, i // 7, i % 7)
            
        layout.addLayout(grid)
        layout.addSpacing(40)
        
        # Random Button
        btn_random = QPushButton("🎲 Random Letter")
        btn_random.setFixedSize(300, 80)
        btn_random.setStyleSheet("""
            QPushButton {
                background: rgba(108, 92, 231, 0.7); color: white; font-size: 28px; font-weight: bold; border-radius: 20px; border: 2px solid #a29bfe;
            }
            QPushButton:hover { background: rgba(108, 92, 231, 1.0); }
        """)
        btn_random.clicked.connect(lambda: self.letter_selected.emit(random.choice(letters)))
        
        layout.addWidget(btn_random, alignment=Qt.AlignmentFlag.AlignCenter)
        layout.addStretch()


class TemplateTracingScreen(QWidget):
    back_requested = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("ModeScreen")
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        
        self.current_letter = 'A'
        self.template_strokes = []
        
        self.user_strokes = []  # List of QPainterPath
        self.current_user_stroke = None
        self.is_drawing = False
        
        self.result_score = None
        self.result_message = ""
        
        # ML Evaluation Components
        self.predictor = CharacterPredictor()
        self.preprocessor = CharacterPreprocessor()
        
        # Animation
        self.anim_timer = QTimer(self)
        self.anim_timer.timeout.connect(self.update_animation)
        self.anim_progress = 0.0
        self.anim_timer.start(30) # ~30fps
        
        # Add UI Elements (Back button overlay)
        # Note: Since this covers the whole screen, we draw the back button in paintEvent or via a child widget
        # For simplicity, we just use the global Exit button to leave this mode, or we can add a child widget.
        self.btn_back = QPushButton("← Back to Selection", self)
        self.btn_back.setStyleSheet("""
            QPushButton {
                background: rgba(0,0,0,0.5); color: #94a3b8; font-size: 20px; border: 1px solid rgba(255,255,255,0.2); padding: 10px; border-radius: 5px;
            }
            QPushButton:hover { color: white; background: rgba(255,255,255,0.2); border: 1px solid white; }
        """)
        self.btn_back.setFixedSize(250, 50)
        self.btn_back.move(40, 40)
        self.btn_back.clicked.connect(self.back_requested.emit)
        # Re-enable mouse events for just this button by not setting WA_TransparentForMouseEvents on the window? 
        # Actually, we need to click it using our dwell cursor.
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, False)

    def set_letter(self, letter: str):
        self.current_letter = letter
        self.template_strokes = get_template(letter)
        self.user_strokes = []
        self.current_user_stroke = None
        self.result_score = None
        self.result_message = ""
        self.anim_progress = 0.0
        self.segmented_preview = None
        
    def map_point(self, nx: float, ny: float) -> QPointF:
        """Map normalized (0-1) coordinates to the center of the screen."""
        w, h = self.width(), self.height()
        margin = 100
        # Maintain the same target width and height as before
        target_w = (w // 2) - margin * 2
        target_h = (h // 2) - margin * 2
        # Clamp target dimensions just in case window is very small
        target_w = max(100, target_w)
        target_h = max(100, target_h)
        
        # Calculate center offsets, then move it slightly higher on the screen
        start_x = (w - target_w) // 2
        start_y = (h - target_h) // 2 - 100
        
        return QPointF(start_x + nx * target_w, start_y + ny * target_h)

    def process_gesture(self, cursor_x, cursor_y, gesture_str):
        if self.result_score is not None:
            if gesture_str == "RESTART":
                self.set_letter(self.current_letter)
            return

        if cursor_x < 0 or cursor_y < 0:
            self.is_drawing = False
            return

        w, h = self.width(), self.height()
        raw_cx, raw_cy = cursor_x * w, cursor_y * h
        
        # EMA Smoothing to prevent jitter and sudden jumps
        alpha = 0.4
        if not hasattr(self, 'smoothed_cx'):
            self.smoothed_cx, self.smoothed_cy = raw_cx, raw_cy
        else:
            # If jump is too large (e.g. > 150px), break stroke and reset smoothing
            dist = math.hypot(raw_cx - self.smoothed_cx, raw_cy - self.smoothed_cy)
            if dist > 150 and self.is_drawing:
                self.is_drawing = False
                self.smoothed_cx, self.smoothed_cy = raw_cx, raw_cy
            else:
                self.smoothed_cx = alpha * raw_cx + (1 - alpha) * self.smoothed_cx
                self.smoothed_cy = alpha * raw_cy + (1 - alpha) * self.smoothed_cy
                
        pt = QPointF(self.smoothed_cx, self.smoothed_cy)
        
        if gesture_str == "DRAWING":
            if not self.is_drawing:
                self.is_drawing = True
                self.current_user_stroke = QPainterPath()
                self.current_user_stroke.moveTo(pt)
                self.user_strokes.append(self.current_user_stroke)
            else:
                self.current_user_stroke.lineTo(pt)
        else:
            self.is_drawing = False
            
        if gesture_str == "ERASING":
            self.user_strokes = []
            
        if gesture_str == "RESTART":
            self.set_letter(self.current_letter)
            
        if gesture_str == "FINISHED":
            self.evaluate_score()
            
        self.update()

    def update_animation(self):
        # Progress loops from 0 to total number of strokes + slightly more for pause
        if not self.template_strokes:
            return
            
        self.anim_progress += 0.02
        max_prog = len(self.template_strokes) + 0.5
        if self.anim_progress > max_prog:
            self.anim_progress = 0.0
            
        self.update()

    def evaluate_score(self):
        if not self.user_strokes:
            self.result_score = 0
            self.result_message = "No drawing detected!"
            return
            
        w, h = self.width(), self.height()
        
        # Calculate dynamic pen thickness to ensure the stroke is ~2.5 pixels thick after downscaling to 20x20
        combined_path = QPainterPath()
        for path in self.user_strokes:
            combined_path.addPath(path)
        bbox = combined_path.boundingRect()
        
        # If bounding box is too small, default to 30
        max_dim = max(bbox.width(), bbox.height())
        if max_dim < 10:
            pen_thickness = 30
        else:
            pen_thickness = int(max(10, 2.5 * max_dim / 20.0))
            
        # 1. Render User Stroke to Grayscale QImage
        user_img = QImage(w, h, QImage.Format.Format_Grayscale8)
        user_img.fill(0)
        painter = QPainter(user_img)
        pen = QPen(Qt.GlobalColor.white, pen_thickness, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for path in self.user_strokes:
            painter.drawPath(path)
        painter.end()
        
        # Convert QImage to Numpy safely handling byte alignment padding
        ptr = user_img.bits()
        ptr.setsize(user_img.sizeInBytes())
        arr = np.array(ptr).reshape((h, user_img.bytesPerLine()))
        arr = arr[:, :w]  # Strip out Qt's 4-byte alignment padding
        
        # 2. Preprocess into 28x28 tensor
        img_28, tensor, bbox = self.preprocessor.process(arr)
        
        if img_28 is not None:
            # Cache the preview image to display it
            h28, w28 = img_28.shape
            self._cached_img28 = np.copy(img_28)
            self.segmented_preview = QImage(self._cached_img28.data, w28, h28, w28, QImage.Format.Format_Grayscale8).copy()
        else:
            self.segmented_preview = None
            
        if tensor is None:
            self.result_score = 0
            self.result_message = "Stroke too small!"
            return
            
        # 3. Predict using ONNX Model
        top_char, top_conf, _ = self.predictor.predict(tensor)
        
        # 4. Formulate Result
        self.result_score = int(top_conf * 100)
        stars = "⭐⭐⭐" if self.result_score >= 70 else ("⭐⭐" if self.result_score >= 40 else "⭐")
        
        if top_char == self.current_letter:
            self.result_message = f"Great Job!\nPredicted: {top_char} (Confidence: {self.result_score}%)\n\n{stars}\n\n(✌️ Peace sign to restart)"
        else:
            self.result_message = f"Oops! I saw a '{top_char}' instead.\nConfidence: {self.result_score}%\nExpected: {self.current_letter}\n\n(✌️ Peace sign to try again)"

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        
        # Draw Dotted Template
        pen_template = QPen(QColor(255, 255, 255, 150), 25, Qt.PenStyle.CustomDashLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        pen_template.setDashPattern([0.1, 1.5])
        painter.setPen(pen_template)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        
        for stroke in self.template_strokes:
            if not stroke: continue
            path = QPainterPath()
            path.moveTo(self.map_point(stroke[0][0], stroke[0][1]))
            for pt in stroke[1:]:
                path.lineTo(self.map_point(pt[0], pt[1]))
            painter.drawPath(path)
            
        # Draw Animated Guide Dot
        stroke_idx = int(self.anim_progress)
        if stroke_idx < len(self.template_strokes):
            stroke = self.template_strokes[stroke_idx]
            sub_progress = self.anim_progress - stroke_idx
            
            # Simple interpolation along the path
            if len(stroke) > 1:
                # Approximate position
                seg_idx = int(sub_progress * (len(stroke) - 1))
                if seg_idx < len(stroke) - 1:
                    p1 = stroke[seg_idx]
                    p2 = stroke[seg_idx + 1]
                    t = (sub_progress * (len(stroke) - 1)) - seg_idx
                    
                    nx = (p1[0] + (p2[0] - p1[0]) * t)
                    ny = (p1[1] + (p2[1] - p1[1]) * t)
                    dot_pt = self.map_point(nx, ny)
                    
                    painter.setPen(Qt.PenStyle.NoPen)
                    painter.setBrush(QColor(0, 206, 201)) # Glowing cyan
                    painter.drawEllipse(dot_pt, 15, 15)
                    
        # Draw User Strokes
        pen_user = QPen(QColor(108, 92, 231, 200), 15, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
        painter.setPen(pen_user)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for path in self.user_strokes:
            painter.drawPath(path)
            
        # Draw Result Overlay
        if self.result_score is not None:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(0, 0, 0, 200))
            painter.drawRect(0, 0, w, h)
            
            painter.setPen(QColor(255, 255, 255))
            font = painter.font()
            font.setPointSize(48)
            font.setBold(True)
            painter.setFont(font)
            
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.result_message)
            
        # Draw Segmented Image Preview at Bottom Right
        if self.segmented_preview is not None:
            preview_size = 200
            margin = 50
            from PyQt6.QtCore import QRect
            dest_rect = QRect(w - preview_size - margin, h - preview_size - margin, preview_size, preview_size)
            
            # Background/Border
            painter.setPen(QPen(QColor(255, 255, 255, 100), 2))
            painter.setBrush(QColor(0, 0, 0, 150))
            painter.drawRect(dest_rect)
            
            # Draw the image
            painter.drawImage(dest_rect, self.segmented_preview)
            
            # Label
            painter.setPen(QColor(255, 255, 255))
            font = painter.font()
            font.setPointSize(14)
            font.setBold(True)
            painter.setFont(font)
            painter.drawText(dest_rect.adjusted(0, -30, 0, 0), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignBottom, "Model Input (28x28 Tensor)")
            
        painter.end()
