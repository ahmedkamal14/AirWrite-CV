"""
Main executable entry point for AirWrite CV Sprint 1.
Runs live webcam stream with frame mirroring and FPS overlay.
"""

import argparse
from pathlib import Path
import sys
import cv2

# Ensure project root directory is in sys.path when script is executed directly
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.camera import CameraStream
from src.hand_tracker import HandTracker
from src.config import CAMERA_CONFIG, DISPLAY_CONFIG, HAND_TRACKER_CONFIG


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="AirWrite CV - Sprint 2 Hand Tracking & Landmark Extraction Demo"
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
    """Run hand tracking pipeline loop."""
    args = parse_args()
    window_name = DISPLAY_CONFIG["window_name"]
    exit_keys = DISPLAY_CONFIG["exit_keys"]

    print("=" * 60)
    print(" AirWrite CV - Sprint 2: Hand Tracking & Landmarks Running")
    print(" Controls: Press 'q' or 'ESC' to exit")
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

                status_str = "Hands: Searching"
                if detected and len(all_landmarks) > 0:
                    status_str = f"Hands: {len(all_landmarks)} Tracked"
                    # Render 21 skeletal landmarks for all detected hands
                    frame = tracker.draw_landmarks(frame, all_landmarks)

                # Draw HUD Badge (FPS + Tracking Status)
                frame = stream.draw_fps_overlay(frame, status_text=status_str)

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
