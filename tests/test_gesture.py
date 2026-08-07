"""
Unit tests for GestureClassifier and GestureStateMachine modules.
"""

import unittest
import numpy as np

from src.gesture import GestureState, GestureClassifier, GestureStateMachine


class TestGestureRecognition(unittest.TestCase):
    """Test suite for gesture classification and state machine debouncing."""

    def setUp(self):
        """Create base synthetic landmark coordinates."""
        # Wrist at (640, 600)
        self.wrist = np.array([640, 600])

    def create_synthetic_hand(
        self, index_up=False, middle_up=False, ring_up=False, pinky_up=False, thumb_up=False
    ) -> np.ndarray:
        """Helper to generate a (21, 2) synthetic landmark array with specific finger extensions."""
        landmarks = np.zeros((21, 2), dtype=np.int32)
        landmarks[0] = [640, 600]  # Wrist

        # Thumb
        landmarks[2] = [580, 520]
        landmarks[4] = [520, 440] if thumb_up else [580, 540]

        # Index
        landmarks[6] = [600, 480]  # PIP
        landmarks[8] = [600, 200] if index_up else [600, 520]  # Tip

        # Middle
        landmarks[10] = [640, 460]  # PIP
        landmarks[12] = [640, 180] if middle_up else [640, 510]  # Tip

        # Ring
        landmarks[14] = [680, 480]  # PIP
        landmarks[16] = [680, 200] if ring_up else [680, 520]  # Tip

        # Pinky
        landmarks[18] = [720, 500]  # PIP
        landmarks[20] = [720, 240] if pinky_up else [720, 530]  # Tip

        return landmarks

    def test_finger_extensions_invalid_input(self):
        """Verify fallback behavior for invalid landmark arrays."""
        ext = GestureClassifier.get_finger_extensions(None)
        for key in ["thumb", "index", "middle", "ring", "pinky"]:
            self.assertFalse(ext[key])

    def test_classify_drawing_pose(self):
        """Verify DRAWING state is identified when only index finger is raised."""
        classifier = GestureClassifier()
        drawing_landmarks = self.create_synthetic_hand(index_up=True)
        raw_state = classifier.classify(drawing_landmarks)
        self.assertEqual(raw_state, GestureState.DRAWING)

    def test_classify_erasing_pose(self):
        """Verify ERASING state is identified when all fingers are extended (open palm)."""
        classifier = GestureClassifier()
        open_palm = self.create_synthetic_hand(
            index_up=True, middle_up=True, ring_up=True, pinky_up=True, thumb_up=True
        )
        raw_state = classifier.classify(open_palm)
        self.assertEqual(raw_state, GestureState.ERASING)

    def test_classify_finished_pose(self):
        """Verify FINISHED state is identified when hand is in a fist (all fingers closed)."""
        classifier = GestureClassifier()
        fist_landmarks = self.create_synthetic_hand(
            index_up=False, middle_up=False, ring_up=False, pinky_up=False, thumb_up=False
        )
        raw_state = classifier.classify(fist_landmarks)
        self.assertEqual(raw_state, GestureState.FINISHED)

    def test_fsm_debouncing(self):
        """Verify FSM transitions require N consecutive identical frames before changing state."""
        fsm = GestureStateMachine(debounce_frames=3, initial_state=GestureState.IDLE)
        drawing_landmarks = self.create_synthetic_hand(index_up=True)

        # Frame 1: Candidate DRAWING count = 1 -> State remains IDLE
        state, changed = fsm.update(drawing_landmarks)
        self.assertEqual(state, GestureState.IDLE)
        self.assertFalse(changed)

        # Frame 2: Candidate DRAWING count = 2 -> State remains IDLE
        state, changed = fsm.update(drawing_landmarks)
        self.assertEqual(state, GestureState.IDLE)
        self.assertFalse(changed)

        # Frame 3: Candidate DRAWING count = 3 -> State transitions to DRAWING
        state, changed = fsm.update(drawing_landmarks)
        self.assertEqual(state, GestureState.DRAWING)
        self.assertTrue(changed)

        # Frame 4: Next frame in DRAWING -> State remains DRAWING, changed=False
        state, changed = fsm.update(drawing_landmarks)
        self.assertEqual(state, GestureState.DRAWING)
        self.assertFalse(changed)

    def test_fsm_transient_noise_rejection(self):
        """Verify single frame noise does not trigger a false state transition."""
        fsm = GestureStateMachine(debounce_frames=3, initial_state=GestureState.IDLE)
        drawing_landmarks = self.create_synthetic_hand(index_up=True)
        idle_landmarks = self.create_synthetic_hand()

        fsm.update(drawing_landmarks)  # Count 1 DRAWING
        fsm.update(drawing_landmarks)  # Count 2 DRAWING

        # Noise frame: transient IDLE pose interrupts sequence
        state, changed = fsm.update(idle_landmarks)
        self.assertEqual(state, GestureState.IDLE)
        self.assertFalse(changed)

        # Sequence resets back to Count 1
        state, changed = fsm.update(drawing_landmarks)
        self.assertEqual(state, GestureState.IDLE)
        self.assertFalse(changed)

    def test_fsm_reset(self):
        """Verify fsm.reset() restores state machine to IDLE."""
        fsm = GestureStateMachine(debounce_frames=1)
        drawing_landmarks = self.create_synthetic_hand(index_up=True)
        fsm.update(drawing_landmarks)
        self.assertEqual(fsm.current_state, GestureState.DRAWING)

        fsm.reset()
        self.assertEqual(fsm.current_state, GestureState.IDLE)


if __name__ == "__main__":
    unittest.main()
