"""Rule-based Peace and Loop gesture detector.

This prototype will later be replaced by the trained temporal model.
"""

from collections import deque
import math
import time

import numpy as np


class GestureDetector:
    PEACE_ON_FRAMES = 5
    PEACE_OFF_FRAMES = 8
    LOOP_IDLE_FRAMES = 12

    def __init__(self):
        self.path = deque()
        self.last_gesture_time = 0.0
        self.cooldown = 1.0
        self.loop_window = 1.2

        self.peace_on_count = 0
        self.peace_off_count = 0
        self.peace_latched = False

        self.loop_latched = False
        self.loop_idle_count = 0
        self.previous_tip = None

    @staticmethod
    def is_peace(landmarks):
        def distance(a, b):
            return float(np.linalg.norm(landmarks[a, :2] - landmarks[b, :2]))

        # Index and middle fingers must be extended.
        index_extended = distance(5, 8) > distance(5, 6) * 1.25
        middle_extended = distance(9, 12) > distance(9, 10) * 1.25

        # Ring and pinky fingers must be folded.
        ring_folded = distance(13, 16) < distance(13, 14) * 1.15
        pinky_folded = distance(17, 20) < distance(17, 18) * 1.15

        # The two raised fingertips must form a visible V.
        palm_width = distance(5, 17)
        v_separation = distance(8, 12)

        fingers_separated = (
            palm_width > 0
            and v_separation > palm_width * 0.25
        )

        return (
            index_extended
            and middle_extended
            and ring_folded
            and pinky_folded
            and fingers_separated
        )
    def _is_loop(self):
        if len(self.path) < 12:
            return False

        points = np.array([p for _, p in self.path], dtype=float)

        width = np.ptp(points[:, 0])
        height = np.ptp(points[:, 1])

        if not (0.035 <= width <= 0.30 and 0.035 <= height <= 0.30):
            return False

        start = points[0]
        end = points[-1]

        if np.linalg.norm(end - start) > max(width, height) * 0.30:
            return False

        center = points.mean(axis=0)
        angles = np.unwrap(
            np.arctan2(
                points[:, 1] - center[1],
                points[:, 0] - center[0],
            )
        )

        total_rotation = abs(angles[-1] - angles[0])

        if total_rotation < math.radians(270):
            return False

        distances = np.linalg.norm(np.diff(points, axis=0), axis=1)
        return float(distances.sum()) > 0.12

    def update(self, landmarks, timestamp=None, *, allow_peace=True, allow_loop=True):
        """Return 'peace', 'loop', or None."""
        now = time.monotonic() if timestamp is None else timestamp

        fingertip = np.asarray(landmarks[8, :2], dtype=float)

        # Peace: require a stable pose and a stable release before rearming.
        peace_active = self.is_peace(landmarks)

        if peace_active:
            self.peace_on_count += 1
            self.peace_off_count = 0
        else:
            self.peace_on_count = 0
            self.peace_off_count += 1

            if self.peace_off_count >= self.PEACE_OFF_FRAMES:
                self.peace_latched = False

        if (
            peace_active
            and not self.peace_latched
            and self.peace_on_count >= self.PEACE_ON_FRAMES
            and allow_peace
            and now - self.last_gesture_time >= self.cooldown
        ):
            self.peace_latched = True
            self.last_gesture_time = now
            self.path.clear()
            self.loop_latched = False
            self.previous_tip = fingertip.copy()
            return "peace"

        if not allow_loop:
            self.path.clear()
            self.previous_tip = fingertip.copy()
            return None

        # Loop: after one detection, require the hand to become still
        # before another loop can be accepted.
        if self.loop_latched:
            if self.previous_tip is not None:
                movement = float(np.linalg.norm(fingertip - self.previous_tip))
                if movement < 0.004:
                    self.loop_idle_count += 1
                else:
                    self.loop_idle_count = 0

            self.previous_tip = fingertip.copy()

            if self.loop_idle_count >= self.LOOP_IDLE_FRAMES:
                self.loop_latched = False
                self.loop_idle_count = 0
                self.path.clear()

            return None

        self.previous_tip = fingertip.copy()

        if peace_active:
            self.path.clear()
            return None

        self.path.append((now, fingertip))

        while self.path and now - self.path[0][0] > self.loop_window:
            self.path.popleft()

        if now - self.last_gesture_time < self.cooldown:
            return None

        if self._is_loop():
            self.path.clear()
            self.loop_latched = True
            self.loop_idle_count = 0
            self.last_gesture_time = now
            return "loop"

        return None

    def reset(self):
        """Clear tracking history without forgetting completed gestures."""
        self.path.clear()
        self.peace_on_count = 0
        self.peace_off_count = 0
        self.loop_idle_count = 0
        self.previous_tip = None
