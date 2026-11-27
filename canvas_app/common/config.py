
# PLACE: canvas_app/common/config.py
"""Tracking, camera and cursor settings in ONE place.

Every module reads its defaults from here. After running
    python -m canvas_app.profile_step3
the profiler prints the values to copy into this file.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass(frozen=True)
class TrackingConfig:
    # ---- MediaPipe Hands
    model_complexity: int = 0
    max_hands: int = 2
    process_scale: float = 0.60
    detection_confidence: float = 0.6
    tracking_confidence: float = 0.5

    # ---- Camera
    camera_index: int = 0
    camera_width: int = 640
    camera_height: int = 480
    camera_fps: int = 30
    threaded_camera: bool = True
    cv_threads: Optional[int] = None

    # ---- Cursor (One Euro filter)
    cursor_region: Tuple[float, float, float, float] = (
        0.2, 0.1, 0.8, 0.7
    )
    cursor_min_cutoff: float = 1.0
    cursor_beta: float = 0.05


TRACKING = TrackingConfig()


def apply_runtime_settings(cfg: TrackingConfig = TRACKING) -> None:
    """Apply process-wide settings before opening the camera."""
    if cfg.cv_threads is not None:
        import cv2

        cv2.setNumThreads(cfg.cv_threads)
