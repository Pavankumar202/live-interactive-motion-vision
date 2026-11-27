# PLACE: canvas_app/perception/hands.py
"""Hand tracking: MediaPipe landmarks -> pointing ray -> smoothed canvas cursor."""
from __future__ import annotations

import math
import time
from typing import Dict, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np

from canvas_app.common.config import TRACKING
from canvas_app.common.packet import HandState, PointingRay
from canvas_app.common.vocabulary import HAND

INDEX_MCP, INDEX_TIP = 5, 8  # MediaPipe landmark indices


class OneEuroFilter:
    """Smooths a signal: heavy smoothing when still (no jitter), light when fast (no lag)."""

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.01, d_cutoff: float = 1.0) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.reset()

    def reset(self) -> None:
        self._x_prev: Optional[float] = None
        self._dx_prev = 0.0
        self._t_prev: Optional[float] = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, x: float, t: float) -> float:
        if self._x_prev is None or self._t_prev is None:
            self._x_prev, self._t_prev = x, t
            return x
        dt = max(t - self._t_prev, 1e-3)
        dx = (x - self._x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1.0 - a) * self._x_prev
        self._x_prev, self._dx_prev, self._t_prev = x_hat, dx_hat, t
        return x_hat


class CursorMapper:
    """Maps the fingertip in the camera image to the canvas.

    Only the central 'active region' of the camera image is used, so you never
    have to reach the edges of the frame to reach the edges of the canvas.
    region = (x0, y0, x1, y1) in image coordinates.
    Defaults come from canvas_app/common/config.py.
    """

    REF = 1000.0  # filters work on a 0..1000 scale so their parameters are easy to tune

    def __init__(self, region: Optional[Tuple[float, float, float, float]] = None,
                 min_cutoff: Optional[float] = None, beta: Optional[float] = None) -> None:
        cfg = TRACKING
        self.region = cfg.cursor_region if region is None else region
        self.smooth = True
        mc = cfg.cursor_min_cutoff if min_cutoff is None else min_cutoff
        b = cfg.cursor_beta if beta is None else beta
        self._fx = OneEuroFilter(mc, b)
        self._fy = OneEuroFilter(mc, b)

    def reset(self) -> None:
        self._fx.reset()
        self._fy.reset()

    def update(self, x: float, y: float, t: float) -> Tuple[float, float]:
        x0, y0, x1, y1 = self.region
        cx = min(max((x - x0) / (x1 - x0), 0.0), 1.0)
        cy = min(max((y - y0) / (y1 - y0), 0.0), 1.0)
        if self.smooth:
            cx = self._fx(cx * self.REF, t) / self.REF
            cy = self._fy(cy * self.REF, t) / self.REF
        return cx, cy


def compute_pointing_ray(points: np.ndarray, frame_w: int, frame_h: int) -> PointingRay:
    """Ray from the index knuckle through the index fingertip.

    The direction is computed in pixel space, so it is not distorted by the
    4:3 shape of the image.
    """
    tip = points[INDEX_TIP]
    base = points[INDEX_MCP]
    dx = float(tip[0] - base[0]) * frame_w
    dy = float(tip[1] - base[1]) * frame_h
    norm = math.hypot(dx, dy)
    if norm < 1e-6:
        direction = (0.0, -1.0)
    else:
        direction = (dx / norm, dy / norm)
    return PointingRay(origin=(float(tip[0]), float(tip[1])), direction=direction)


class HandTracker:
    """Tracks the right hand (see vocabulary.HAND) and returns a HandState or None.

    Frames must already be mirrored (Camera does this). MediaPipe then reports
    handedness as the user sees their own hand. If the label looks swapped on your
    machine, create the tracker with swap_handedness=True.

    Cost settings (defaults from config.py):
      model_complexity  0 = lite model, 1 = full model.
      max_hands         MediaPipe only skips its palm detector when it is already tracking this
                        many hands. With 2 and one visible hand, the detector runs on EVERY frame.
                        With 1 it runs only when the hand is lost. Trade-off: with 1, MediaPipe
                        sticks to whichever hand it found first, so a visible left hand can hide
                        the right hand until the left one leaves the frame.
      process_scale     MediaPipe is fed a resized copy of the frame (landmarks are normalised,
                        so the pointing ray and cursor mapping do not change).

    After every process() call:
      self.timings        milliseconds spent in 'prep', 'mediapipe' and 'post'
      self.rejected_hand  True if a hand was seen but it was not the right hand
    """

    def __init__(self, model_complexity: Optional[int] = None, max_hands: Optional[int] = None,
                 process_scale: Optional[float] = None, detection_confidence: Optional[float] = None,
                 tracking_confidence: Optional[float] = None, swap_handedness: bool = False,
                 cursor: Optional[CursorMapper] = None) -> None:
        cfg = TRACKING
        self.model_complexity = cfg.model_complexity if model_complexity is None else model_complexity
        self.max_hands = cfg.max_hands if max_hands is None else max_hands
        self.process_scale = cfg.process_scale if process_scale is None else process_scale
        det = cfg.detection_confidence if detection_confidence is None else detection_confidence
        trk = cfg.tracking_confidence if tracking_confidence is None else tracking_confidence

        self._hands = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=self.max_hands,
            model_complexity=self.model_complexity,
            min_detection_confidence=det,
            min_tracking_confidence=trk,
        )
        self._swap = swap_handedness
        self.cursor = cursor or CursorMapper()
        self._want = HAND.lower()
        self.timings: Dict[str, float] = {"prep": 0.0, "mediapipe": 0.0, "post": 0.0}
        self.rejected_hand = False

    def process(self, frame_bgr: np.ndarray, timestamp: float) -> Optional[HandState]:
        t0 = time.perf_counter()
        h, w = frame_bgr.shape[:2]
        src = frame_bgr
        if self.process_scale < 0.999:
            src = cv2.resize(frame_bgr, None, fx=self.process_scale, fy=self.process_scale,
                             interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(src, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        t1 = time.perf_counter()

        result = self._hands.process(rgb)
        t2 = time.perf_counter()

        best = None
        seen_any = False
        if result.multi_hand_landmarks and result.multi_handedness:
            for landmarks, handed in zip(result.multi_hand_landmarks, result.multi_handedness):
                seen_any = True
                label = handed.classification[0].label.lower()
                if self._swap:
                    label = "left" if label == "right" else "right"
                score = float(handed.classification[0].score)
                if label == self._want and (best is None or score > best[2]):
                    best = (landmarks, label, score)

        self.rejected_hand = seen_any and best is None
        state: Optional[HandState] = None
        if best is None:
            self.cursor.reset()
        else:
            landmarks, label, score = best
            points = np.array([[p.x, p.y, p.z] for p in landmarks.landmark], dtype=np.float32)
            ray = compute_pointing_ray(points, w, h)  # original frame size: same aspect as the copy
            cursor = self.cursor.update(ray.origin[0], ray.origin[1], timestamp)
            state = HandState(landmarks=points, handedness=label.capitalize(), score=score,
                              ray=ray, cursor=cursor)
        t3 = time.perf_counter()

        self.timings = {"prep": (t1 - t0) * 1000.0, "mediapipe": (t2 - t1) * 1000.0,
                        "post": (t3 - t2) * 1000.0}
        return state

    def close(self) -> None:
        self._hands.close()