"""
Main executable entry point for AirWrite CV Sprint 1.
Runs live webcam stream with frame mirroring and FPS overlay.
"""

import argparse
from pathlib import Path
import sys
import cv2
import numpy as np

# Ensure project root directory is in sys.path when script is executed directly
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.camera import CameraStream
from src.hand_tracker import HandTracker
from src.gesture import GestureStateMachine, GestureState
from src.canvas import VirtualCanvas
from src.config import (
    CAMERA_CONFIG,
    DISPLAY_CONFIG,
    HAND_TRACKER_CONFIG,
    GESTURE_CONFIG,
    CANVAS_CONFIG,
)


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="AirWrite CV - Sprint 4 Virtual Pen & Live Canvas Demo"
    )
    parser.add_argument(
        "--camera-id",
        type=int,
        default=CAMERA_CONFIG["camera_id"],
        help=f"Webcam device index (default: {CAMERA_CONFIG['camera_id']})",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=CAMERA_CONFIG["frame_width"],
        help=f"Frame width resolution (default: {CAMERA_CONFIG['frame_width']})",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=CAMERA_CONFIG["frame_height"],
        help=f"Frame height resolution (default: {CAMERA_CONFIG['frame_height']})",
    )
    parser.add_argument(
        "--no-flip",
        action="store_true",
        help="Disable horizontal frame mirroring",
    )
    return parser.parse_args()


def main() -> None:
    """Run virtual pen and live canvas pipeline loop."""
    args = parse_args()
    window_name = DISPLAY_CONFIG["window_name"]
    exit_keys = DISPLAY_CONFIG["exit_keys"]
    clear_keys = CANVAS_CONFIG["clear_keys"]

    fsm = GestureStateMachine(debounce_frames=GESTURE_CONFIG["debounce_frames"])
    state_colors = GESTURE_CONFIG["state_colors"]
    canvas = VirtualCanvas(
        width=args.width,
        height=args.height,
        pen_color=CANVAS_CONFIG["pen_color"],
        pen_thickness=CANVAS_CONFIG["pen_thickness"],
    )

    print("=" * 60)
    print(" AirWrite CV - Sprint 4: Virtual Pen & Canvas Running")
    print(" Controls: Raise index finger to DRAW | Open palm/Fist to STOP")
    print(" Clear Canvas: Press 'c' or 'SPACE'")
    print(" Exit: Press 'q' or 'ESC'")
    print("=" * 60)

    try:
        with CameraStream(
            camera_id=args.camera_id,
            width=args.width,
            height=args.height,
            flip_horizontal=not args.no_flip,
        ) as stream, HandTracker(
            max_num_hands=HAND_TRACKER_CONFIG["max_num_hands"],
            min_detection_confidence=HAND_TRACKER_CONFIG["min_detection_confidence"],
            min_tracking_confidence=HAND_TRACKER_CONFIG["min_tracking_confidence"],
        ) as tracker:

            cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(window_name, args.width, args.height)

            while True:
                ret, frame = stream.read()
                if not ret or frame is None:
                    print("[WARNING] Failed to grab frame from camera stream. Exiting loop.")
                    break

                # Process hand tracking
                detected, all_landmarks, _ = tracker.process(frame)

                primary_landmarks = (
                    all_landmarks[0] if (detected and len(all_landmarks) > 0) else None
                )

                # Update FSM with primary hand landmarks
                current_state, state_changed = fsm.update(primary_landmarks)

                if state_changed:
                    print(f"[STATE EVENT] Gesture State Transition -> {current_state.value}")

                # Virtual Pen Drawing & Palm Eraser Logic
                index_tip = (
                    tuple(primary_landmarks[8]) if primary_landmarks is not None else None
                )
                is_drawing = current_state == GestureState.DRAWING
                canvas.draw_stroke(index_tip, is_drawing=is_drawing)

                # Open Palm Eraser Logic
                palm_center = None
                if current_state == GestureState.ERASING and primary_landmarks is not None:
                    # Palm center from key palm joint landmarks (0: Wrist, 5: Index MCP, 9: Middle MCP, 17: Pinky MCP)
                    palm_pts = primary_landmarks[[0, 5, 9, 17]]
                    palm_center = (int(np.mean(palm_pts[:, 0])), int(np.mean(palm_pts[:, 1])))
                    canvas.erase_at(palm_center, radius=CANVAS_CONFIG["eraser_radius"])

                # Blend Canvas Overlay onto live frame
                frame = canvas.blend(frame)

                # Render Eraser Indicator Overlay if Open Palm is active
                if palm_center is not None:
                    frame = canvas.draw_eraser_overlay(
                        frame, palm_center, radius=CANVAS_CONFIG["eraser_radius"]
                    )

                if detected and len(all_landmarks) > 0:
                    # Render 21 skeletal landmarks for all detected hands
                    frame = tracker.draw_landmarks(frame, all_landmarks)

                # Draw HUD Badge (FPS + Debounced Gesture State)
                status_str = f"State: {current_state.value}"
                status_color = state_colors.get(current_state.value, (150, 160, 175))

                frame = stream.draw_fps_overlay(
                    frame, status_text=status_str, status_color=status_color
                )

                # Render frame in window
                cv2.imshow(window_name, frame)

                # Check window close button (X)
                if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                    print("[INFO] Window closed by user.")
                    break

                # Check keypress
                key = cv2.waitKey(1) & 0xFF
                if key in exit_keys:
                    print("[INFO] Termination key pressed. Exiting...")
                    break
                elif key in clear_keys:
                    canvas.clear()
                    print("[INFO] Virtual canvas cleared.")

    except RuntimeError as err:
        print(f"[ERROR] {err}", file=sys.stderr)
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user.")
    finally:
        cv2.destroyAllWindows()
        print("[INFO] Camera pipeline released and OpenCV windows closed cleanly.")


if __name__ == "__main__":
    main()
