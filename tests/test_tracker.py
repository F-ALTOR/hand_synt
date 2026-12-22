import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tracker import HandTracker


def make_landmarks(thumb=(0.4, 0.3), index=(0.5, 0.5)):
    """Fake landmark list with only the points the tracker reads."""
    points = [SimpleNamespace(x=0.0, y=0.0, z=0.0) for _ in range(21)]
    points[4] = SimpleNamespace(x=thumb[0], y=thumb[1], z=0.0)
    points[8] = SimpleNamespace(x=index[0], y=index[1], z=0.1)
    return SimpleNamespace(landmark=points)


def make_results(labels_and_landmarks):
    landmarks_list = [lm for _, lm in labels_and_landmarks]
    handedness = [
        SimpleNamespace(classification=[SimpleNamespace(label=label)])
        for label, _ in labels_and_landmarks
    ]
    return SimpleNamespace(
        multi_hand_landmarks=landmarks_list,
        multi_handedness=handedness,
    )


class HandTrackerMockedTest(unittest.TestCase):
    """Exercise process_frame logic without running MediaPipe."""

    def setUp(self):
        with mock.patch('mediapipe.solutions.hands.Hands'):
            self.tracker = HandTracker()
        self.tracker.hands = mock.MagicMock()
        self.tracker.mp_draw = mock.MagicMock()

    def test_single_hand_dict(self):
        landmarks = make_landmarks(thumb=(0.4, 0.3), index=(0.5, 0.5))
        self.tracker.hands.process.return_value = make_results([('Left', landmarks)])

        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        out_frame, hands = self.tracker.process_frame(frame)

        self.assertIs(out_frame, frame)
        self.assertEqual(len(hands), 1)
        hand = hands[0]
        self.assertEqual(hand['label'], 'Left')
        self.assertEqual(hand['x'], 0.5)
        self.assertEqual(hand['y'], 0.5)
        self.assertEqual(hand['z'], 0.1)
        self.assertAlmostEqual(hand['pinch_distance'], (0.01 + 0.04) ** 0.5, places=6)

    def test_two_hands(self):
        results = make_results([
            ('Left', make_landmarks()),
            ('Right', make_landmarks(thumb=(0.1, 0.1), index=(0.2, 0.2))),
        ])
        self.tracker.hands.process.return_value = results

        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        _, hands = self.tracker.process_frame(frame)

        self.assertEqual([h['label'] for h in hands], ['Left', 'Right'])
        self.tracker.mp_draw.draw_landmarks.assert_called()

    def test_no_hands_detected(self):
        self.tracker.hands.process.return_value = SimpleNamespace(
            multi_hand_landmarks=None, multi_handedness=None)

        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        out_frame, hands = self.tracker.process_frame(frame)

        self.assertIs(out_frame, frame)
        self.assertEqual(hands, [])


class HandTrackerLiveTest(unittest.TestCase):
    """Run the real MediaPipe pipeline on a synthetic frame."""

    def test_process_blank_frame(self):
        tracker = HandTracker()
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        out_frame, hands = tracker.process_frame(frame)
        self.assertEqual(out_frame.shape, frame.shape)
        self.assertEqual(hands, [])


if __name__ == '__main__':
    unittest.main()