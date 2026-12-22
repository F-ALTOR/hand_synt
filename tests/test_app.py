import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import SCALES, map_gestures, split_hands


class MapGesturesTest(unittest.TestCase):
    def test_no_hands_gives_quiet_defaults(self):
        params = map_gestures(None, None)
        self.assertEqual(params['vol_left'], 0.0)
        self.assertEqual(params['vol_right'], 0.0)
        self.assertEqual(params['freq_left'], 220.0)
        self.assertEqual(params['freq_right'], 440.0)
        self.assertEqual(params['morph'], 0.0)
        self.assertEqual(params['cutoff'], 1.0)
        self.assertEqual(params['echo_feedback'], 0.4)

    def test_left_hand_pitch_and_volume(self):
        left = {'label': 'Left', 'x': 0.5, 'y': 0.5, 'z': 0.0,
                'pinch_distance': 0.095}
        params = map_gestures(left, None)
        self.assertAlmostEqual(params['freq_left'], 80.0 + 0.5 * 600.0)
        self.assertAlmostEqual(params['vol_left'], (0.095 - 0.02) / 0.15)
        self.assertEqual(params['vol_right'], 0.0)

    def test_pinch_volume_clipped(self):
        left = {'label': 'Left', 'x': 0.5, 'y': 0.5, 'z': 0.0,
                'pinch_distance': 0.5}
        params = map_gestures(left, None)
        self.assertEqual(params['vol_left'], 1.0)

    def test_both_hands_interactions(self):
        left = {'label': 'Left', 'x': 0.2, 'y': 0.6, 'z': 0.0,
                'pinch_distance': 0.0}
        right = {'label': 'Right', 'x': 0.6, 'y': 0.2, 'z': 0.0,
                 'pinch_distance': 0.0}
        params = map_gestures(left, right)

        # dist = hypot(0.4, 0.4) -> cutoff = dist * 1.8
        import math
        expected_cutoff = min(0.4 * math.sqrt(2) * 1.8, 1.0)
        self.assertAlmostEqual(params['cutoff'], expected_cutoff, places=6)
        # avg_y = 0.4 -> echo = 0.6 * 0.8
        self.assertAlmostEqual(params['echo_feedback'], 0.6 * 0.8, places=6)
        # height_diff = 0.4 -> morph clipped to ~1.0
        self.assertAlmostEqual(params['morph'], 1.0, places=6)

    def test_scale_list_order(self):
        self.assertEqual(SCALES[0], 'pentatonic_major')
        self.assertIn('chromatic', SCALES)


class SplitHandsTest(unittest.TestCase):
    def test_split_by_label(self):
        hands = [
            {'label': 'Right', 'x': 0.1, 'y': 0.1, 'z': 0.0, 'pinch_distance': 0.0},
            {'label': 'Left', 'x': 0.9, 'y': 0.9, 'z': 0.0, 'pinch_distance': 0.0},
        ]
        left, right = split_hands(hands)
        self.assertEqual(left['x'], 0.9)
        self.assertEqual(right['x'], 0.1)

    def test_empty(self):
        left, right = split_hands([])
        self.assertIsNone(left)
        self.assertIsNone(right)


if __name__ == '__main__':
    unittest.main()