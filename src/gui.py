import sys
from pathlib import Path
import time
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, 
    QHBoxLayout, QPushButton, QLabel, QStackedWidget, QGridLayout
)
from PyQt6.QtCore import Qt, QPoint, QTimer, pyqtSignal, QRectF
from PyQt6.QtGui import QPainter, QColor, QPen, QPixmap

# Ensure project root directory is in sys.path when script is executed directly
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.cv_worker import CVWorker
from src.ui.mode_tracing import LetterSelectionScreen, TemplateTracingScreen


class AirCursorWidget(QWidget):
    """
    Overlay widget that draws the air cursor and hover progress ring.
    It moves freely over the main window.
    """
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(80, 80)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setWindowFlags(Qt.WindowType.FramelessWindowHint | Qt.WindowType.Tool)
        
        self.progress = 0.0  # 0.0 to 1.0
        self.is_hovering = False
        self.cursor_pos = QPoint(0, 0)
        
        self.hide()

    def update_state(self, is_hovering: bool, progress: float):
        self.is_hovering = is_hovering
        self.progress = progress
        self.update()  # Trigger paintEvent

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        # Draw inner glowing dot
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(255, 255, 255))
        painter.drawEllipse(35, 35, 10, 10)

        # Draw progress ring if hovering
        if self.is_hovering and self.progress > 0:
            pen = QPen(QColor(0, 206, 201)) # Secondary color
            if self.progress >= 1.0:
                pen = QPen(QColor(0, 184, 148)) # Green success
                pen.setWidth(6)
            else:
                pen.setWidth(4)
            
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            
            # Draw arc (angle in 1/16ths of a degree)
            # Start at 90 degrees (top), draw negative angle
            start_angle = 90 * 16
            span_angle = int(-360 * self.progress * 16)
            
            rect = QRectF(10, 10, 60, 60)
            painter.drawArc(rect, start_angle, span_angle)
            
        painter.end()


class GlassButton(QPushButton):
    """Custom styled QPushButton mimicking Glassmorphism."""
    def __init__(self, text, parent=None):
        super().__init__(text, parent)
        self.setMinimumSize(250, 300)
        self.setStyleSheet("""
            QPushButton {
                background-color: rgba(255, 255, 255, 0.05);
                border: 1px solid rgba(255, 255, 255, 0.1);
                border-radius: 20px;
                color: #f8fafc;
                font-size: 24px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: rgba(255, 255, 255, 0.15);
                border: 2px solid #00CEC9;
            }
        """)

class AirWriteMainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("AirWrite CV - Touchless Menu")
        self.setMinimumSize(1280, 720)
        self.setStyleSheet("""
            QMainWindow { background-color: black; }
            QWidget#CentralWidget { background: transparent; }
            QStackedWidget { background: transparent; }
            QWidget#MenuWidget { background: transparent; }
            QWidget#ModeScreen { background: transparent; }
        """)
        
        # Main Layout & Stack
        self.central_widget = QWidget()
        self.central_widget.setObjectName("CentralWidget")
        self.setCentralWidget(self.central_widget)
        self.layout = QVBoxLayout(self.central_widget)
        self.layout.setContentsMargins(0, 0, 0, 0)
        
        # Camera Background layer (Full screen stretch)
        self.camera_label = QLabel(self)
        self.camera_label.setScaledContents(True)
        self.camera_label.resize(self.width(), self.height())
        self.camera_label.lower() # Send to back
        
        # Create UI Stack (sits on top of camera)
        self.stack = QStackedWidget()
        self.stack.setStyleSheet("background: transparent;")
        
        self.init_main_menu()
        
        # Initialize Mode 1 Screens
        self.screen_letter_select = LetterSelectionScreen(self)
        self.screen_tracing = TemplateTracingScreen(self)
        self.stack.addWidget(self.screen_letter_select)
        self.stack.addWidget(self.screen_tracing)
        
        self.screen_letter_select.back_requested.connect(lambda: self.stack.setCurrentIndex(0))
        self.screen_letter_select.letter_selected.connect(self.start_tracing)
        
        self.screen_tracing.back_requested.connect(lambda: self.stack.setCurrentIndex(1))

        # Placeholder for other modes
        self.init_mode_screen("Missing Letter Puzzles", "mode_missing")
        self.init_mode_screen("Air Match Challenge", "mode_match")
        
        self.layout.addWidget(self.stack)

        # Air Cursor & Hover Logic
        self.air_cursor = AirCursorWidget(self)
        self.hovered_widget = None
        self.hover_start_time = 0
        self.DWELL_TIME_SEC = 1.8
        
        # Start CV Worker Thread
        self.cv_worker = CVWorker()
        self.cv_worker.frame_ready.connect(self.handle_frame)
        self.cv_worker.start()

        # Global Exit Button (Top Right)
        self.btn_exit = QPushButton("❌ Exit", self)
        self.btn_exit.setStyleSheet("""
            QPushButton {
                background: rgba(255, 0, 0, 0.3); color: white; font-size: 20px; border: 1px solid rgba(255, 0, 0, 0.5); padding: 10px 20px; border-radius: 10px;
            }
            QPushButton:hover { background: rgba(255, 0, 0, 0.6); border: 1px solid white; }
        """)
        self.btn_exit.setFixedSize(120, 50)
        self.btn_exit.clicked.connect(self.close)
        self.btn_exit.show()
        self.btn_exit.raise_()

        # Set Full Screen Mode last so resizeEvent catches all widgets
        self.showFullScreen()

    def start_tracing(self, letter: str):
        self.screen_tracing.set_letter(letter)
        self.stack.setCurrentWidget(self.screen_tracing)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        # Ensure camera covers window
        self.camera_label.resize(self.width(), self.height())
        # Update exit button position
        if hasattr(self, 'btn_exit'):
            self.btn_exit.move(self.width() - 160, 40)

    def init_main_menu(self):
        menu_widget = QWidget()
        menu_widget.setObjectName("MenuWidget")
        layout = QVBoxLayout(menu_widget)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        
        title = QLabel("AirWrite CV")
        title.setStyleSheet("font-size: 64px; font-weight: bold; color: white;")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        
        subtitle = QLabel("Use your index finger to select a mode")
        subtitle.setStyleSheet("font-size: 24px; color: #94a3b8;")
        subtitle.setAlignment(Qt.AlignmentFlag.AlignCenter)
        
        layout.addWidget(title)
        layout.addWidget(subtitle)
        layout.addSpacing(50)
        
        # Buttons Grid
        btn_layout = QHBoxLayout()
        btn_layout.setSpacing(80)
        btn_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        
        self.btn_dotted = GlassButton("Dotted\nGuide")
        self.btn_missing = GlassButton("Missing\nLetter")
        self.btn_match = GlassButton("Air\nMatch")
        
        self.btn_dotted.clicked.connect(lambda: self.stack.setCurrentIndex(1))
        self.btn_missing.clicked.connect(lambda: self.stack.setCurrentIndex(2))
        self.btn_match.clicked.connect(lambda: self.stack.setCurrentIndex(3))
        
        btn_layout.addWidget(self.btn_dotted)
        btn_layout.addWidget(self.btn_missing)
        btn_layout.addWidget(self.btn_match)
        
        layout.addLayout(btn_layout)
        self.stack.addWidget(menu_widget)

    def init_mode_screen(self, title_text, mode_id):
        screen = QWidget()
        screen.setObjectName("ModeScreen")
        layout = QVBoxLayout(screen)
        layout.setContentsMargins(40, 40, 40, 40)
        
        btn_back = QPushButton("← Back to Menu")
        btn_back.setStyleSheet("""
            QPushButton {
                background: rgba(0,0,0,0.5); color: #94a3b8; font-size: 20px; border: 1px solid rgba(255,255,255,0.2); padding: 10px; border-radius: 5px;
            }
            QPushButton:hover { color: white; background: rgba(255,255,255,0.2); border: 1px solid white; }
        """)
        btn_back.setFixedSize(200, 50)
        btn_back.clicked.connect(lambda: self.stack.setCurrentIndex(0))
        
        title = QLabel(title_text)
        title.setStyleSheet("font-size: 48px; color: white; font-weight: bold;")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        
        # Invisible spacer so the camera can be seen clearly behind
        spacer = QWidget()
        spacer.setFixedSize(800, 600)
        
        layout.addWidget(btn_back)
        layout.addWidget(title)
        layout.addWidget(spacer, alignment=Qt.AlignmentFlag.AlignCenter)
        layout.addStretch()
        
        self.stack.addWidget(screen)

    def handle_frame(self, q_img, cursor_x, cursor_y, gesture_str):
        # Update background camera feed
        self.camera_label.setPixmap(QPixmap.fromImage(q_img))
        
        if cursor_x < 0 or cursor_y < 0:
            self.air_cursor.hide()
            self.reset_hover()
        else:
            self.air_cursor.show()
            w, h = self.width(), self.height()
            cx = int(cursor_x * w)
            cy = int(cursor_y * h)
            self.air_cursor.move(cx - 40, cy - 40)
            
            # Hover logic (only if not drawing)
            if gesture_str != "DRAWING":
                global_pos = self.mapToGlobal(QPoint(cx, cy))
                widget_under_cursor = QApplication.widgetAt(global_pos)
                if isinstance(widget_under_cursor, QPushButton):
                    if self.hovered_widget != widget_under_cursor:
                        self.reset_hover()
                        self.hovered_widget = widget_under_cursor
                        self.hover_start_time = time.time()
                    else:
                        elapsed = time.time() - self.hover_start_time
                        progress = min(elapsed / self.DWELL_TIME_SEC, 1.0)
                        self.air_cursor.update_state(True, progress)
                        if progress >= 1.0:
                            self.hovered_widget.click()
                            self.reset_hover()
                else:
                    self.reset_hover()
            else:
                self.reset_hover()
                
        # Route gesture data to Tracing Mode if active
        if self.stack.currentWidget() == self.screen_tracing:
            self.screen_tracing.process_gesture(cursor_x, cursor_y, gesture_str)

    def reset_hover(self):
        self.hovered_widget = None
        self.air_cursor.update_state(False, 0.0)

    def closeEvent(self, event):
        """Cleanly shutdown threads on exit."""
        self.cv_worker.stop()
        super().closeEvent(event)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    
    window = AirWriteMainWindow()
    window.show()
    
    sys.exit(app.exec())
