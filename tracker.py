"""Webcam hand tracking built on MediaPipe Hands."""

import cv2
import mediapipe as mp


class HandTracker:
    """Detects hands in a BGR frame and returns normalized landmark data.

    The frame is annotated in place with hand landmarks so it can be shown
    directly in an OpenCV window.
    """

    def __init__(self):
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.mp_draw = mp.solutions.drawing_utils

    def process_frame(self, frame):
        """Draw landmarks on the frame and collect per-hand data.

        Returns ``(frame, hands)`` where each entry of ``hands`` is a dict:

        - ``label``: ``'Left'`` or ``'Right'`` (as reported by MediaPipe)
        - ``x``/``y``/``z``: index fingertip position in normalized
          coordinates (0..1 for x and y)
        - ``pinch_distance``: 2-D distance between thumb and index fingertips
        """
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb_frame)

        hands_data = []
        if results.multi_hand_landmarks and results.multi_handedness:
            for idx, landmarks in enumerate(results.multi_hand_landmarks):
                self.mp_draw.draw_landmarks(
                    frame, landmarks, self.mp_hands.HAND_CONNECTIONS
                )

                label = results.multi_handedness[idx].classification[0].label
                index_tip = landmarks.landmark[8]
                thumb_tip = landmarks.landmark[4]

                hands_data.append({
                    'label': label,
                    'x': index_tip.x,
                    'y': index_tip.y,
                    'z': index_tip.z,
                    'pinch_distance': (
                        (index_tip.x - thumb_tip.x) ** 2
                        + (index_tip.y - thumb_tip.y) ** 2
                    ) ** 0.5,
                })

        return frame, hands_data