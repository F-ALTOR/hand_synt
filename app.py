"""hand_synt - play a two-voice synthesizer with your hands.

Opens a webcam, tracks hands with MediaPipe and maps gestures to synth
parameters in real time:

- left hand:  height -> pitch of voice 1, thumb/index pinch -> volume
- right hand: height -> pitch of voice 2, pinch -> volume
- both hands: distance -> low-pass cutoff, average height -> echo feedback,
              vertical difference -> sine-to-saw morph

Keys: q = quit, s = cycle scale.
"""

import argparse

import cv2
import numpy as np

from synth import SynthEngine
from tracker import HandTracker

SCALES = ['pentatonic_major', 'minor', 'major', 'chromatic']


def map_gestures(left_hand, right_hand):
    """Translate detected hands into synth parameters.

    Either hand may be None. Returns a dict with keys ``freq_left``,
    ``vol_left``, ``freq_right``, ``vol_right``, ``morph``, ``cutoff`` and
    ``echo_feedback``.
    """
    params = {
        'freq_left': 220.0,
        'vol_left': 0.0,
        'freq_right': 440.0,
        'vol_right': 0.0,
        'morph': 0.0,
        'cutoff': 1.0,
        'echo_feedback': 0.4,
    }

    if left_hand:
        params['freq_left'] = 80.0 + (1.0 - left_hand['y']) * 600.0
        params['vol_left'] = float(
            np.clip((left_hand['pinch_distance'] - 0.02) / 0.15, 0.0, 1.0)
        )

    if right_hand:
        params['freq_right'] = 150.0 + (1.0 - right_hand['y']) * 800.0
        params['vol_right'] = float(
            np.clip((right_hand['pinch_distance'] - 0.02) / 0.15, 0.0, 1.0)
        )

    if left_hand and right_hand:
        dist = np.hypot(
            left_hand['x'] - right_hand['x'],
            left_hand['y'] - right_hand['y'],
        )
        params['cutoff'] = float(np.clip(dist * 1.8, 0.05, 1.0))

        avg_y = (left_hand['y'] + right_hand['y']) / 2.0
        params['echo_feedback'] = float(np.clip((1.0 - avg_y) * 0.8, 0.0, 0.8))

        height_diff = abs(left_hand['y'] - right_hand['y'])
        params['morph'] = float(np.clip(height_diff * 2.5, 0.0, 1.0))

    return params


def split_hands(hands):
    """Split a list of hand dicts into (left, right) by label."""
    left_hand = None
    right_hand = None
    for hand in hands:
        if hand['label'] == 'Left':
            left_hand = hand
        elif hand['label'] == 'Right':
            right_hand = hand
    return left_hand, right_hand


def draw_overlay(frame, left_hand, right_hand, params, scale_name, synth):
    """Draw performance grid, hand markers and HUD on the frame."""
    h, w, _ = frame.shape

    # background performance grid
    for i in range(1, 4):
        cv2.line(frame, (0, int(h * i / 4)), (w, int(h * i / 4)), (40, 40, 40), 1)
        cv2.line(frame, (int(w * i / 4), 0), (int(w * i / 4), h), (40, 40, 40), 1)

    if left_hand:
        lx, ly = int(left_hand['x'] * w), int(left_hand['y'] * h)
        cv2.circle(frame, (lx, ly), int(params['vol_left'] * 30 + 10), (0, 255, 255), 2)
        cv2.circle(frame, (lx, ly), 5, (0, 255, 255), -1)

    if right_hand:
        rx, ry = int(right_hand['x'] * w), int(right_hand['y'] * h)
        cv2.circle(frame, (rx, ry), int(params['vol_right'] * 30 + 10), (255, 0, 255), 2)
        cv2.circle(frame, (rx, ry), 5, (255, 0, 255), -1)

    if left_hand and right_hand:
        lx, ly = int(left_hand['x'] * w), int(left_hand['y'] * h)
        rx, ry = int(right_hand['x'] * w), int(right_hand['y'] * h)

        dist = np.hypot(left_hand['x'] - right_hand['x'],
                        left_hand['y'] - right_hand['y'])
        color_intensity = int(params['morph'] * 255)
        line_color = (255 - color_intensity, int(params['cutoff'] * 255), color_intensity)
        cv2.line(frame, (lx, ly), (rx, ry), line_color, 3)

        mx, my = (lx + rx) // 2, (ly + ry) // 2
        cv2.circle(frame, (mx, my), int(dist * 100), line_color, 1)

        cv2.putText(frame, f"Filter Cutoff: {int(params['cutoff'] * 100)}%",
                    (mx - 70, my - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.45, line_color, 1)
        cv2.putText(frame, f"Wave Morph: {int(params['morph'] * 100)}%",
                    (mx - 70, my - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, line_color, 1)
        cv2.putText(frame, f"Echo Feedback: {int(params['echo_feedback'] * 100)}%",
                    (mx - 70, my + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, line_color, 1)

    cv2.rectangle(frame, (5, 5), (320, 120), (20, 20, 20), -1)
    cv2.rectangle(frame, (5, 5), (320, 120), (100, 100, 100), 1)

    cv2.putText(frame, f"hand_synt - Scale: {scale_name.upper()}", (15, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    cv2.putText(frame, f"Voice 1 L: {int(synth.freq_left)}Hz (Vol: {params['vol_left']:.2f})",
                (15, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    cv2.putText(frame, f"Voice 2 R: {int(synth.freq_right)}Hz (Vol: {params['vol_right']:.2f})",
                (15, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 255), 1)
    cv2.putText(frame,
                f"Echo FB: {int(params['echo_feedback'] * 100)}% | "
                f"Morph: {int(params['morph'] * 100)}%",
                (15, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)


def main():
    parser = argparse.ArgumentParser(
        description='Play a two-voice synthesizer with hand gestures.')
    parser.add_argument('--camera', type=int, default=0,
                        help='webcam index (default: 0)')
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"hand_synt: cannot open camera {args.camera}")

    try:
        synth = SynthEngine()
    except Exception as exc:
        cap.release()
        raise SystemExit(f"hand_synt: could not open audio output: {exc}")

    tracker = HandTracker()
    scale_idx = 0

    print("hand_synt running. Press 'q' to quit, 's' to cycle scales.")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)

        frame, hands = tracker.process_frame(frame)
        left_hand, right_hand = split_hands(hands)

        params = map_gestures(left_hand, right_hand)
        synth.set_params(
            params['freq_left'], params['vol_left'],
            params['freq_right'], params['vol_right'],
            params['morph'], params['cutoff'],
            scale_name=SCALES[scale_idx],
            echo_feedback=params['echo_feedback'],
        )

        draw_overlay(frame, left_hand, right_hand, params, SCALES[scale_idx], synth)

        cv2.imshow('hand_synt', frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            scale_idx = (scale_idx + 1) % len(SCALES)
            print(f"Scale switched to: {SCALES[scale_idx]}")

    cap.release()
    cv2.destroyAllWindows()
    synth.close()


if __name__ == '__main__':
    main()