# PLACE: canvas_app/demo_cursor.py
"""Live demo: webcam + hand tracking + head orientation + speech."""

from __future__ import annotations

import time
from collections import deque

import cv2
import mediapipe as mp
import numpy as np

from canvas_app.common.camera import Camera
from canvas_app.common.config import TRACKING, apply_runtime_settings
from canvas_app.common.packet import FramePacket
from canvas_app.perception.face import FaceTracker
from canvas_app.perception.hands import HandTracker
from canvas_app.perception.speech import SpeechListener


PANEL_W, PANEL_H = 640, 480
WINDOW = 30

HAND_CONNECTIONS = list(mp.solutions.hands.HAND_CONNECTIONS)

TAGS = {
    ord("1"): "1-right-still",
    ord("2"): "2-right-fast",
    ord("3"): "3-left-first-then-right",
    ord("4"): "4-left-only-then-removed",
}


def draw_hand(view: np.ndarray, points: np.ndarray) -> None:
    px = [(int(p[0] * PANEL_W), int(p[1] * PANEL_H)) for p in points]

    for a, b in HAND_CONNECTIONS:
        cv2.line(view, px[a], px[b], (255, 255, 255), 2)

    for p in px:
        cv2.circle(view, p, 3, (0, 200, 255), -1)


def make_canvas(packet: FramePacket) -> np.ndarray:
    canvas = np.full((PANEL_H, PANEL_W, 3), 40, dtype=np.uint8)

    cv2.rectangle(
        canvas,
        (0, 0),
        (PANEL_W - 1, PANEL_H - 1),
        (90, 90, 90),
        2,
    )

    hand = packet.hand

    if hand is not None:
        cx = int(hand.cursor[0] * PANEL_W)
        cy = int(hand.cursor[1] * PANEL_H)

        dx, dy = hand.ray.direction

        cv2.line(
            canvas,
            (cx, cy),
            (int(cx + dx * 90), int(cy + dy * 90)),
            (0, 255, 255),
            2,
        )

        cv2.circle(canvas, (cx, cy), 10, (0, 255, 0), -1)

    return canvas


def put_text(
    img: np.ndarray,
    text: str,
    y: int,
    color=(255, 255, 255),
) -> None:
    cv2.putText(
        img,
        text,
        (10, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        color,
        2,
        cv2.LINE_AA,
    )


def main() -> None:
    apply_runtime_settings()

    tracker = HandTracker()
    face_tracker = FaceTracker()
    speech = SpeechListener(device=0)

    tag = "0-untagged"
    latest_speech = "Waiting for speech..."

    loop_times = deque(maxlen=WINDOW)
    fps = 0.0

    acc = {
        k: []
        for k in (
            "read",
            "prep",
            "mp",
            "post",
            "face_prep",
            "face_mp",
            "face_pose",
            "render",
            "display",
            "loop",
            "age",
        )
    }

    hand_frames = 0
    face_frames = 0
    rejected_frames = 0
    skipped_frames = 0
    prev_index = -1

    try:
        speech.start()
        print("Speech listener started. Speak a command.")

        with Camera(
            index=TRACKING.camera_index,
            width=TRACKING.camera_width,
            height=TRACKING.camera_height,
            fps=TRACKING.camera_fps,
            threaded=TRACKING.threaded_camera,
        ) as cam:

            print(
                f"Camera size: {cam.size} | "
                f"max_hands={tracker.max_hands} | "
                f"complexity={tracker.model_complexity} | "
                f"process_scale={TRACKING.process_scale} | "
                f"threaded_camera={TRACKING.threaded_camera}."
            )
            print("Keys: 1-4 tag, s smooth, q quit.")

            prev_loop_end = time.perf_counter()

            while True:
                t_start = time.perf_counter()

                item = cam.read()
                t_read = time.perf_counter()

                if item is None:
                    continue

                frame, timestamp, index = item

                if prev_index >= 0 and index > prev_index + 1:
                    skipped_frames += index - prev_index - 1

                prev_index = index

                packet = FramePacket(
                    timestamp=timestamp,
                    frame_index=index,
                )

                # Collect speech events without blocking camera tracking.
                packet.words = speech.drain_events()

                if packet.words:
                    latest_speech = " ".join(
                        event.word for event in packet.words
                    )
                    print(f"Speech recognized: {latest_speech}")

                # Hand tracking
                packet.hand = tracker.process(frame, timestamp)

                # Head orientation tracking
                packet.head_yaw, packet.head_pitch = face_tracker.process(
                    frame,
                    timestamp,
                )

                t_track = time.perf_counter()

                view = cv2.resize(frame, (PANEL_W, PANEL_H))

                x0, y0, x1, y1 = tracker.cursor.region

                cv2.rectangle(
                    view,
                    (int(x0 * PANEL_W), int(y0 * PANEL_H)),
                    (int(x1 * PANEL_W), int(y1 * PANEL_H)),
                    (255, 120, 0),
                    2,
                )

                if packet.hand is not None:
                    draw_hand(view, packet.hand.landmarks)

                    put_text(
                        view,
                        f"{packet.hand.handedness} hand "
                        f"score {packet.hand.score:.2f}",
                        25,
                        (0, 255, 0),
                    )
                else:
                    msg = (
                        "Left hand ignored"
                        if tracker.rejected_hand
                        else "Show your RIGHT hand"
                    )
                    put_text(view, msg, 25, (0, 0, 255))

                # Head orientation
                if packet.head_yaw is not None:
                    put_text(
                        view,
                        f"Head yaw: {packet.head_yaw:+.1f} deg",
                        55,
                        (0, 255, 255),
                    )
                    put_text(
                        view,
                        f"Head pitch: {packet.head_pitch:+.1f} deg",
                        85,
                        (0, 255, 255),
                    )
                else:
                    put_text(
                        view,
                        "Face not detected",
                        55,
                        (0, 0, 255),
                    )

                # Latest recognized speech
                put_text(
                    view,
                    f"Speech: {latest_speech[:55]}",
                    115,
                    (255, 255, 0),
                )

                put_text(
                    view,
                    f"TAG: {tag}",
                    PANEL_H - 15,
                    (0, 255, 255),
                )

                canvas = make_canvas(packet)

                put_text(
                    canvas,
                    f"{fps:.1f} FPS | Smoothing: "
                    f"{'ON' if tracker.cursor.smooth else 'OFF'}",
                    25,
                )

                t_render = time.perf_counter()

                cv2.imshow(
                    "Step 4 - Hand + Face + Speech (q = quit)",
                    np.hstack([view, canvas]),
                )

                key = cv2.waitKey(1) & 0xFF
                t_end = time.perf_counter()

                loop_times.append(t_end - prev_loop_end)
                prev_loop_end = t_end

                fps = len(loop_times) / max(sum(loop_times), 1e-6)

                # Performance measurements
                acc["read"].append((t_read - t_start) * 1000)
                acc["prep"].append(tracker.timings["prep"])
                acc["mp"].append(tracker.timings["mediapipe"])
                acc["post"].append(tracker.timings["post"])

                acc["face_prep"].append(face_tracker.timings["prep"])
                acc["face_mp"].append(face_tracker.timings["mediapipe"])
                acc["face_pose"].append(face_tracker.timings["pose"])

                acc["render"].append((t_render - t_track) * 1000)
                acc["display"].append((t_end - t_render) * 1000)
                acc["loop"].append((t_end - t_start) * 1000)
                acc["age"].append((t_track - timestamp) * 1000)

                hand_frames += packet.hand is not None
                face_frames += packet.head_yaw is not None
                rejected_frames += tracker.rejected_hand

                if len(acc["loop"]) >= WINDOW:
                    n = len(acc["loop"])

                    avg = {
                        k: sum(v) / n
                        for k, v in acc.items()
                    }

                    print(
                        f"[{tag}] FPS {fps:5.1f} | "
                        f"read {avg['read']:5.1f} | "
                        f"hand MP {avg['mp']:5.2f} | "
                        f"face MP {avg['face_mp']:5.2f} | "
                        f"face prep {avg['face_prep']:4.2f} | "
                        f"face pose {avg['face_pose']:4.2f} | "
                        f"render {avg['render']:4.2f} | "
                        f"display {avg['display']:5.1f} | "
                        f"age {avg['age']:5.1f} ms | "
                        f"skipped {skipped_frames} | "
                        f"hands {hand_frames}/{n} | "
                        f"faces {face_frames}/{n} | "
                        f"rejected {rejected_frames}/{n} | "
                        f"speech queue overflow {speech.overflow_count}"
                    )

                    for values in acc.values():
                        values.clear()

                    hand_frames = 0
                    face_frames = 0
                    rejected_frames = 0
                    skipped_frames = 0

                if key == ord("q"):
                    break

                if key == ord("s"):
                    tracker.cursor.smooth = not tracker.cursor.smooth
                    tracker.cursor.reset()

                if key in TAGS:
                    tag = TAGS[key]

                    for values in acc.values():
                        values.clear()

                    hand_frames = 0
                    face_frames = 0
                    rejected_frames = 0
                    skipped_frames = 0

                    print(f"--- tag set: {tag} ---")

    finally:
        speech.close()
        tracker.close()
        face_tracker.close()
        cv2.destroyAllWindows()

        print("Speech listener closed.")
        print("Speech queue overflows:", speech.overflow_count)
        print("Speech last error:", speech.last_error)


if __name__ == "__main__":
    main()
