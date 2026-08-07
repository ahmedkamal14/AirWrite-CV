"""
Computer Vision Worker Thread for PyQt6.
Offloads OpenCV camera reading and MediaPipe processing from the main GUI thread.
"""

import cv2
import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal
from PyQt6.QtGui import QImage

from src.camera import CameraStream
from src.hand_tracker import HandTracker
from src.gesture import GestureState, GestureStateMachine
from src.config import CAMERA_CONFIG


class CVWorker(QThread):
    """
    Background thread running the uncapped OpenCV pipeline.
    Emits the processed RGB QImage, the index finger coordinates, and gesture state.
    """
    # Signals to communicate with the main GUI thread
    # Frame (QImage), Cursor X (float), Cursor Y (float), GestureState (str)
    frame_ready = pyqtSignal(QImage, float, float, str)
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.running = True
        
        self.stream = CameraStream(
            camera_id=CAMERA_CONFIG["camera_id"],
            width=CAMERA_CONFIG["frame_width"],
            height=CAMERA_CONFIG["frame_height"],
        )
        self.tracker = HandTracker()
        self.gesture_fsm = GestureStateMachine()

    def run(self):
        """Main CV loop running at maximum possible hardware FPS."""
        self.stream.start()
        
        while self.running:
            ret, frame = self.stream.read()
            if not ret or frame is None:
                self.msleep(5)
                continue
            
            # Process Hand Tracking
            detected, all_landmarks, _ = self.tracker.process(frame)
            
            cursor_x, cursor_y = -1.0, -1.0
            gesture_str = "IDLE"
            
            # Update Gesture State Machine
            primary_landmarks = all_landmarks[0] if detected and len(all_landmarks) > 0 else None
            current_state, _ = self.gesture_fsm.update(primary_landmarks)
            gesture_str = current_state.value
            
            if detected and len(all_landmarks) > 0:
                primary_landmarks = all_landmarks[0]
                index_tip = primary_landmarks[8]
                
                # Normalize coordinates (0.0 to 1.0)
                h, w, _ = frame.shape
                cursor_x = index_tip[0] / w
                cursor_y = index_tip[1] / h
                
                # Draw hand landmarks
                frame = self.tracker.draw_landmarks(frame, all_landmarks)
                
                # Draw a debug circle exactly on the camera frame so user sees their index tip clearly
                cv2.circle(frame, tuple(index_tip), 12, (0, 255, 255), -1)
            
            # Convert BGR (OpenCV) to RGB (PyQt6)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Create QImage from raw data
            h, w, ch = rgb_frame.shape
            bytes_per_line = ch * w
            
            # Note: q_img must not lose reference to the underlying rgb_frame data buffer
            q_img = QImage(rgb_frame.data, w, h, bytes_per_line, QImage.Format.Format_RGB888)
            
            # Because QImage shares memory with rgb_frame, we MUST force a deep copy 
            # before emitting to another thread to prevent memory corruption!
            q_img = q_img.copy()

            # Emit signals
            self.frame_ready.emit(q_img, cursor_x, cursor_y, gesture_str)

    def stop(self):
        """Safely terminates the background CV loop."""
        self.running = False
        self.wait()
        self.stream.stop()
