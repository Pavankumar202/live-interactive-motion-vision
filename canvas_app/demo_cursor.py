
"""Live demo: webcam + perception + interactive digital canvas."""

from __future__ import annotations

import time
from collections import deque

import cv2
import mediapipe as mp
import numpy as np

from canvas_app.canvas.engine import CanvasEngine
from canvas_app.common.camera import Camera
from canvas_app.common.config import TRACKING, apply_runtime_settings
from canvas_app.common.packet import FramePacket
from canvas_app.perception.face import FaceTracker
from canvas_app.perception.gestures import GestureDetector
from canvas_app.perception.hands import HandTracker
from canvas_app.perception.speech import SpeechListener


PANEL_W, PANEL_H = 640, 480
WINDOW = 30
WINDOW_NAME = "Phase 2 - Live Perception + Digital Canvas"

HAND_CONNECTIONS = list(mp.solutions.hands.HAND_CONNECTIONS)

TAGS = {
    ord("5"): "1-right-still",
    ord("6"): "2-right-fast",
    ord("7"): "3-left-first-then-right",
    ord("8"): "4-left-only-then-removed",
}

PINCH_START = 0.32
PINCH_RELEASE = 1.0
RELEASE_CONFIRM_FRAMES = 8
PINCH_START_CONFIRM_FRAMES = 5
TRACKING_LOSS_GRACE_FRAMES = 6


def draw_hand(view: np.ndarray, points: np.ndarray) -> None:
    px = [
        (int(p[0] * PANEL_W), int(p[1] * PANEL_H))
        for p in points
    ]

    for a, b in HAND_CONNECTIONS:
        cv2.line(view, px[a], px[b], (255, 255, 255), 2)

    for p in px:
        cv2.circle(view, p, 3, (0, 200, 255), -1)


def get_pinch_ratio(landmarks: np.ndarray) -> float:
    thumb_tip = landmarks[4, :2]
    index_tip = landmarks[8, :2]
    index_mcp = landmarks[5, :2]
    pinky_mcp = landmarks[17, :2]

    pinch_distance = np.linalg.norm(thumb_tip - index_tip)
    palm_width = np.linalg.norm(index_mcp - pinky_mcp)

    if palm_width < 1e-6:
        return 1.0

    return float(pinch_distance / palm_width)



def is_index_extended(landmarks: np.ndarray) -> bool:
    index_length = np.linalg.norm(landmarks[5, :2] - landmarks[8, :2])
    proximal_length = np.linalg.norm(landmarks[5, :2] - landmarks[6, :2])
    return float(index_length) > float(proximal_length) * 1.25


def clamp_drag_coordinates(x: float, y: float) -> tuple[float, float]:
    """Clamp normalized canvas coordinates to [0.0, 1.0]."""
    return (
        min(1.0, max(0.0, float(x))),
        min(1.0, max(0.0, float(y))),
    )


def select_canvas_object(canvas_engine: CanvasEngine, x: float, y: float):
    """Select at a point and return the engine's selected id.

    Coordinates are clamped to [0.0, 1.0]. A miss clears
    ``canvas_engine.selected_id``. Callers must store this return value
    so their local ``selected_id`` stays identical to it.
    """
    x, y = clamp_drag_coordinates(x, y)
    canvas_engine.select_at(x, y)
    return canvas_engine.selected_id


def put_text(img, text, y, color=(255, 255, 255)):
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
    gesture_detector = GestureDetector()
    canvas_engine = CanvasEngine(PANEL_W, PANEL_H)

    tag = "0-untagged"
    latest_speech = "Waiting for speech..."

    shape = "circle"
    color_names = list(canvas_engine.COLORS)
    color_index = 0
    selected_id = None

    dragging = False
    hand_pinching = False
    pinch_offset_x = 0.0
    pinch_offset_y = 0.0
    pinch_ratio = 1.0
    pinch_release_frames = 0
    pinch_start_frames = 0
    pinch_rejected = False
    tracking_loss_frames = 0

    # Mouse callback: coordinates refer to the displayed 1280x480 image.
    def mouse_callback(event, x, y, flags, userdata):
        nonlocal selected_id, dragging, hand_pinching
        nonlocal pinch_offset_x, pinch_offset_y
        nonlocal pinch_release_frames, tracking_loss_frames
        nonlocal pinch_start_frames, pinch_rejected

        on_canvas = (
            PANEL_W <= x < PANEL_W * 2
            and 0 <= y < PANEL_H
        )

        if event == cv2.EVENT_LBUTTONDOWN and on_canvas:
            nx = (x - PANEL_W) / PANEL_W
            ny = y / PANEL_H

            hand_pinching = False
            pinch_release_frames = 0
            pinch_start_frames = 0
            pinch_rejected = False
            tracking_loss_frames = 0
            canvas_engine.end_drag()

            selected_id = canvas_engine.create(
                shape,
                nx,
                ny,
                color=canvas_engine.COLORS[color_names[color_index]],
            )

            print(
                f"Mouse click registered: "
                f"object={selected_id}, shape={shape}, "
                f"position=({nx:.3f}, {ny:.3f})"
            )

        elif event == cv2.EVENT_RBUTTONDOWN and on_canvas:
            nx, ny = clamp_drag_coordinates(
                (x - PANEL_W) / PANEL_W,
                y / PANEL_H,
            )

            hand_pinching = False
            pinch_release_frames = 0
            tracking_loss_frames = 0
            canvas_engine.end_drag()

            selected_id = select_canvas_object(canvas_engine, nx, ny)
            dragging = selected_id is not None

            if dragging:
                canvas_engine.begin_drag(selected_id)
                print(f"Mouse selected object: {selected_id}")

        elif event == cv2.EVENT_MOUSEMOVE and dragging:
            if selected_id is not None and on_canvas:
                nx, ny = clamp_drag_coordinates(
                    (x - PANEL_W) / PANEL_W,
                    y / PANEL_H,
                )
                canvas_engine.move(selected_id, nx, ny)

        elif event == cv2.EVENT_RBUTTONUP:
            canvas_engine.end_drag()
            dragging = False

    loop_times = deque(maxlen=WINDOW)
    fps = 0.0

    acc = {
        k: [] for k in (
            "read", "prep", "mp", "post",
            "face_prep", "face_mp", "face_pose",
            "render", "display", "loop", "age",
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

        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(WINDOW_NAME, mouse_callback)

        print(f"Camera + canvas window: {WINDOW_NAME}")

        print("\nCanvas controls:")
        print("  Left-click canvas : Create selected shape")
        print("  Right-click + drag: Select and move")
        print("  Hand pinch + move : Select and drag an object")
        print("  Hand release      : Stop hand dragging")
        print("  Peace gesture     : Create object")
        print("  Loop gesture      : Change object color")
        print("  1                 : Circle")
        print("  2                 : Square")
        print("  3                 : Triangle")
        print("  C                 : Change color")
        print("  D / Delete        : Delete selected")
        print("  U                 : Undo")
        print("  X                 : Clear canvas")
        print("  Q                 : Quit")
        print("\nPerception controls:")
        print("  5-8               : Set perception tags")
        print("  S                 : Toggle cursor smoothing\n")

        with Camera(
            index=TRACKING.camera_index,
            width=TRACKING.camera_width,
            height=TRACKING.camera_height,
            fps=TRACKING.camera_fps,
            threaded=TRACKING.threaded_camera,
        ) as cam:

            print(f"Camera size: {cam.size}")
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

                packet.words = speech.drain_events()

                if packet.words:
                    latest_speech = " ".join(
                        event.word for event in packet.words
                    )
                    print(f"Speech recognized: {latest_speech}")

                packet.hand = tracker.process(frame, timestamp)

                # Hand-to-canvas pinch interaction with tracking-loss grace.
                if packet.hand is None:
                    if hand_pinching:
                        tracking_loss_frames += 1

                        if tracking_loss_frames > TRACKING_LOSS_GRACE_FRAMES:
                            canvas_engine.end_drag()
                            hand_pinching = False
                            pinch_release_frames = 0
                            tracking_loss_frames = 0
                            print("Hand tracking lost; drag released")

                    pinch_ratio = 1.0
                    pinch_start_frames = 0

                else:
                    tracking_loss_frames = 0

                    pinch_ratio = get_pinch_ratio(
                        packet.hand.landmarks
                    )

                    cursor_x, cursor_y = packet.hand.cursor

                    if not dragging:
                        if hand_pinching:
                            if pinch_ratio >= PINCH_RELEASE:
                                pinch_release_frames += 1
                            else:
                                pinch_release_frames = 0

                            if pinch_release_frames >= RELEASE_CONFIRM_FRAMES:
                                canvas_engine.end_drag()
                                hand_pinching = False
                                pinch_release_frames = 0
                                print("Hand drag released")

                            elif selected_id is not None:
                                drag_x, drag_y = clamp_drag_coordinates(
                                    cursor_x + pinch_offset_x,
                                    cursor_y + pinch_offset_y,
                                )
                                moved = canvas_engine.move(
                                    selected_id,
                                    drag_x,
                                    drag_y,
                                )

                                obj = next(
                                    (
                                        item
                                        for item in canvas_engine.objects
                                        if item.object_id == selected_id
                                    ),
                                    None,
                                )

                                if obj is not None:
                                    print(
                                        f"DRAG moved={moved} "
                                        f"ratio={pinch_ratio:.2f} "
                                        f"cursor=({cursor_x:.3f},{cursor_y:.3f}) "
                                        f"object=({obj.x:.3f},{obj.y:.3f})"
                                    )

                        elif pinch_rejected:
                            # Do not retry a rejected pinch until the hand opens.
                            if pinch_ratio >= PINCH_RELEASE:
                                pinch_release_frames += 1
                            else:
                                pinch_release_frames = 0

                            if pinch_release_frames >= RELEASE_CONFIRM_FRAMES:
                                pinch_rejected = False
                                pinch_release_frames = 0

                        else:
                            pinch_candidate = (
                                pinch_ratio <= PINCH_START
                                and not gesture_detector.is_peace(
                                    packet.hand.landmarks
                                )
                            )

                            if pinch_candidate:
                                pinch_start_frames += 1
                            else:
                                pinch_start_frames = 0

                            if pinch_start_frames >= PINCH_START_CONFIRM_FRAMES:
                                pinch_start_frames = 0
                                pinch_release_frames = 0

                                select_x, select_y = clamp_drag_coordinates(
                                    cursor_x,
                                    cursor_y,
                                )
                                selected_id = select_canvas_object(
                                    canvas_engine,
                                    select_x,
                                    select_y,
                                )

                                if selected_id is not None:
                                    obj = next(
                                        item for item in canvas_engine.objects
                                        if item.object_id == selected_id
                                    )
                                    pinch_offset_x = obj.x - cursor_x
                                    pinch_offset_y = obj.y - cursor_y

                                    hand_pinching = True
                                    canvas_engine.end_drag()
                                    canvas_engine.begin_drag(selected_id)
                                    print(
                                        f"Hand selected object: {selected_id}"
                                    )
                                else:
                                    pinch_rejected = True
                                    print(
                                        "Hand pinch rejected: no object under cursor"
                                    )

                # Peace and Loop gesture actions.
                # Keep updating Peace release state even during pinch.
                if packet.hand is None:
                    gesture_detector.reset()
                else:
                    detected_gesture = gesture_detector.update(
                        packet.hand.landmarks,
                        timestamp,
                        allow_peace=not hand_pinching,
                        allow_loop=not hand_pinching,
                    )

                    if not hand_pinching:
                        cursor_x, cursor_y = packet.hand.cursor

                        if detected_gesture == "peace":
                            create_x, create_y = clamp_drag_coordinates(
                                cursor_x,
                                cursor_y,
                            )
                            selected_id = canvas_engine.create(
                                shape,
                                create_x,
                                create_y,
                                color=canvas_engine.COLORS[
                                    color_names[color_index]
                                ],
                            )
                            print(
                                f"PEACE -> CREATE: object={selected_id}, "
                                f"shape={shape}"
                            )

                        elif detected_gesture == "loop":
                            select_x, select_y = clamp_drag_coordinates(
                                cursor_x,
                                cursor_y,
                            )
                            selected_id = select_canvas_object(
                                canvas_engine,
                                select_x,
                                select_y,
                            )

                            if selected_id is not None:
                                color_index = (
                                    color_index + 1
                                ) % len(color_names)

                                canvas_engine.color_selected(
                                    canvas_engine.COLORS[
                                        color_names[color_index]
                                    ]
                                )

                                print(
                                    f"LOOP -> COLOR: object={selected_id}, "
                                    f"color={color_names[color_index]}"
                                )
                            else:
                                print(
                                    "LOOP detected, but no object "
                                    "is under the cursor"
                                )

                # Face tracking.
                packet.head_yaw, packet.head_pitch = face_tracker.process(
                    frame,
                    timestamp,
                )

                t_track = time.perf_counter()

                # Webcam panel.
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
                    put_text(view, "Face not detected", 55, (0, 0, 255))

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

                # Canvas panel.
                canvas = canvas_engine.render()

                if packet.hand is not None:
                    cx = int(packet.hand.cursor[0] * PANEL_W)
                    cy = int(packet.hand.cursor[1] * PANEL_H)

                    dx, dy = packet.hand.ray.direction

                    cv2.line(
                        canvas,
                        (cx, cy),
                        (int(cx + dx * 70), int(cy + dy * 70)),
                        (0, 255, 255),
                        2,
                    )

                    cursor_color = (
                        (0, 0, 255)
                        if hand_pinching
                        else (0, 255, 0)
                    )

                    cv2.circle(
                        canvas,
                        (cx, cy),
                        9,
                        cursor_color,
                        -1,
                    )

                put_text(
                    canvas,
                    f"{fps:.1f} FPS | Objects: {len(canvas_engine.objects)}",
                    25,
                )
                put_text(
                    canvas,
                    f"Shape: {shape} | Color: {color_names[color_index]}",
                    50,
                    (0, 255, 255),
                )
                put_text(
                    canvas,
                    f"Selected: {selected_id}",
                    75,
                    (180, 180, 180),
                )

                interaction_status = (
                    "HAND PINCH ACTIVE"
                    if hand_pinching
                    else "Hand: point or pinch"
                )

                put_text(
                    canvas,
                    interaction_status,
                    100,
                    (0, 0, 255) if hand_pinching else (180, 180, 180),
                )
                put_text(
                    canvas,
                    f"Pinch ratio: {pinch_ratio:.2f}",
                    125,
                    (180, 180, 180),
                )
                put_text(
                    canvas,
                    "1 Circle | 2 Square | 3 Triangle",
                    PANEL_H - 35,
                    (180, 180, 180),
                )
                put_text(
                    canvas,
                    "Hand pinch: select + drag | Mouse also supported",
                    PANEL_H - 15,
                    (180, 180, 180),
                )

                t_render = time.perf_counter()

                combined = np.hstack([view, canvas])
                cv2.imshow(WINDOW_NAME, combined)

                key = cv2.waitKey(1) & 0xFF
                t_end = time.perf_counter()

                loop_times.append(t_end - prev_loop_end)
                prev_loop_end = t_end
                fps = len(loop_times) / max(sum(loop_times), 1e-6)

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
                        f"hand MP {avg['mp']:5.2f} | "
                        f"face MP {avg['face_mp']:5.2f} | "
                        f"render {avg['render']:4.2f} | "
                        f"display {avg['display']:5.1f} | "
                        f"age {avg['age']:5.1f} ms | "
                        f"skipped {skipped_frames} | "
                        f"hands {hand_frames}/{n} | "
                        f"faces {face_frames}/{n} | "
                        f"rejected {rejected_frames}/{n} | "
                        f"speech overflow {speech.overflow_count}"
                    )

                    for values in acc.values():
                        values.clear()

                    hand_frames = 0
                    face_frames = 0
                    rejected_frames = 0
                    skipped_frames = 0

                # Keyboard controls.
                if key == ord("q"):
                    canvas_engine.end_drag()
                    break

                elif key == ord("s"):
                    tracker.cursor.smooth = not tracker.cursor.smooth
                    tracker.cursor.reset()
                    print("Cursor smoothing:", tracker.cursor.smooth)

                elif key in TAGS:
                    tag = TAGS[key]

                    for values in acc.values():
                        values.clear()

                    hand_frames = 0
                    face_frames = 0
                    rejected_frames = 0
                    skipped_frames = 0

                    print(f"--- tag set: {tag} ---")

                elif key == ord("1"):
                    shape = "circle"
                    print("Selected shape: circle")

                elif key == ord("2"):
                    shape = "square"
                    print("Selected shape: square")

                elif key == ord("3"):
                    shape = "triangle"
                    print("Selected shape: triangle")

                elif key == ord("c"):
                    color_index = (
                        color_index + 1
                    ) % len(color_names)
                    print("Selected color:", color_names[color_index])

                elif key in (ord("d"), 8, 127):
                    canvas_engine.end_drag()
                    canvas_engine.delete(selected_id)
                    selected_id = None

                elif key == ord("u"):
                    canvas_engine.end_drag()
                    canvas_engine.undo()
                    selected_id = canvas_engine.selected_id

                elif key == ord("x"):
                    canvas_engine.end_drag()
                    canvas_engine.clear()
                    selected_id = None

    finally:
        canvas_engine.end_drag()
        speech.close()
        tracker.close()
        face_tracker.close()
        cv2.destroyAllWindows()

        print("Speech listener closed.")
        print("Speech queue overflows:", speech.overflow_count)
        print("Speech last error:", speech.last_error)


if __name__ == "__main__":
    main()
