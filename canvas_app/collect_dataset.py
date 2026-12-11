"""Record labelled 32-frame hand-landmark clips for Phase 3."""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from canvas_app.common.camera import Camera
from canvas_app.common.config import TRACKING, apply_runtime_settings
from canvas_app.common.vocabulary import ALL_CLASSES, NON_COMMAND, SEQUENCE_FRAMES
from canvas_app.perception.hands import HandTracker


CAPTURE_SECONDS = 1.2
COUNTDOWN_SECONDS = 2
MIN_TRACKED_FRAMES = 10


def resample_clip(rows, start_time):
    """Resample captured frames to the model's fixed sequence length."""
    source_times = np.asarray([row[0] for row in rows], dtype=np.float64)
    target_times = np.linspace(
        source_times[0], source_times[-1], SEQUENCE_FRAMES
    )

    indices = np.abs(
        source_times[:, None] - target_times[None, :]
    ).argmin(axis=0)

    landmarks = np.stack([rows[i][1] for i in indices]).astype(np.float32)
    present = np.asarray([rows[i][2] for i in indices], dtype=np.uint8)
    timestamps = (target_times - start_time).astype(np.float64)

    return landmarks, present, timestamps



def run_continuous(camera, tracker, output_dir, args):
    """Record natural activity in consecutive 36-frame windows."""
    window_size = 36
    rows = []
    recording = False
    saved = 0

    print("\\nCONTINUOUS NON-COMMAND RECORDING")
    print("SPACE: start recording / stop recording")
    print("Q: quit")
    print("Perform natural everyday movements, not command gestures.")

    while True:
        packet = camera.read()
        if packet is None:
            continue

        frame, timestamp, _ = packet
        hand = tracker.process(frame, timestamp)

        if recording:
            if hand is None:
                points = np.zeros((21, 3), dtype=np.float32)
                present = 0
            else:
                points = hand.landmarks.copy()
                present = 1

            rows.append((timestamp, points, present))

            while len(rows) >= window_size:
                window = rows[:window_size]
                rows = rows[window_size:]

                landmarks, present_array, timestamps = resample_clip(
                    window, window[0][0]
                )
                tracked = sum(row[2] for row in window)

                clip_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                output_path = output_dir / f"{clip_id}_{NON_COMMAND}.npz"

                metadata = {
                    "participant_id": args.participant,
                    "session_id": args.session,
                    "clip_id": clip_id,
                    "label": NON_COMMAND,
                    "context": "non_command",
                    "spoken_command": "",
                    "notes": "Continuous natural-movement recording",
                    "raw_frame_count": len(window),
                    "tracked_frame_count": tracked,
                    "capture_seconds": round(
                        window[-1][0] - window[0][0], 3
                    ),
                    "sequence_frames": SEQUENCE_FRAMES,
                    "num_landmarks": 21,
                    "camera_resolution": camera_resolution,
                    "hand": "right",
                    "created_at": datetime.now().isoformat(timespec="seconds"),
                }

                np.savez_compressed(
                    output_path,
                    landmarks=landmarks,
                    hand_present=present_array,
                    timestamps=timestamps,
                    metadata_json=np.asarray(json.dumps(metadata)),
                )

                saved += 1
                print(
                    f"Saved {output_path.name} | "
                    f"tracked {tracked}/{len(window)} frames"
                )

        status = "RECORDING" if recording else "READY"
        color = (0, 0, 255) if recording else (0, 255, 0)
        cv2.putText(
            frame,
            f"{status} | Saved: {saved} | SPACE=start/stop | Q=quit",
            (12, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
        )
        cv2.imshow("Continuous Non-Command Recorder", frame)

        key = cv2.waitKey(1) & 0xFF

        if key in (ord("q"), ord("Q")):
            break

        if key == 32:
            if not recording:
                rows = []
                recording = True
                print("Recording started.")
            else:
                recording = False
                print(
                    f"Recording stopped. Discarded {len(rows)} "
                    "incomplete frames."
                )
                rows = []

    print(f"Continuous recording ended. Saved {saved} clips.")
    return saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--participant", required=True, help="Participant ID, e.g. P01")
    parser.add_argument("--session", default="S01", help="Session ID, e.g. S01")
    parser.add_argument(
        "--context",
        choices=("gesture", "non_command", "conflict"),
        default="gesture",
        help="Type of recording session",
    )
    parser.add_argument(
        "--spoken-command",
        default="",
        help="Spoken command used in a conflict scenario, if applicable",
    )
    parser.add_argument("--notes", default="", help="Optional session notes")
    parser.add_argument(
        "--output",
        default="data/gesture_dataset",
        help="Dataset output directory",
    )
    parser.add_argument(
        "--continuous",
        action="store_true",
        help="Record continuous non-command activity in 1.2-second windows",
    )
    args = parser.parse_args()

    if args.continuous and args.context != "non_command":
        parser.error("--continuous requires --context non_command")

    output_dir = Path(args.output) / args.participant / args.session
    output_dir.mkdir(parents=True, exist_ok=True)

    apply_runtime_settings()

    camera = None
    tracker = None
    selected_label = ALL_CLASSES[0]
    saved_count = 0

    print("\nPHASE 3 DATASET RECORDER")
    print("-----------------------")
    for i, label in enumerate(ALL_CLASSES, start=1):
        print(f"  {i}: {label}")
    print("\nKeys: 1-9 select label | SPACE record | Q quit")
    print(f"Context: {args.context}")
    print(f"Output:  {output_dir}\n")

    try:
        camera = Camera(
            index=TRACKING.camera_index,
            width=TRACKING.camera_width,
            height=TRACKING.camera_height,
            fps=TRACKING.camera_fps,
            mirror=True,
            threaded=TRACKING.threaded_camera,
        )
        tracker = HandTracker()
        actual_camera_width, actual_camera_height = camera.size
        camera_resolution = {
            "width": actual_camera_width,
            "height": actual_camera_height,
        }
        print(
            f"Actual camera resolution: "
            f"{actual_camera_width}x{actual_camera_height}"
        )

        if args.continuous:
            run_continuous(camera, tracker, output_dir, args)
            return

        while True:
            packet = camera.read()
            if packet is None:
                continue

            frame, timestamp, frame_index = packet
            hand = tracker.process(frame, timestamp)

            preview = frame.copy()
            status = (
                f"Label: {selected_label} | Context: {args.context} | "
                f"Saved: {saved_count}"
            )
            cv2.putText(
                preview, status, (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2
            )
            cv2.putText(
                preview, "SPACE=record  1-9=label  Q=quit",
                (12, 55), cv2.FONT_HERSHEY_SIMPLEX,
                0.5, (255, 255, 255), 1
            )
            if hand is not None:
                cv2.putText(
                    preview, "RIGHT HAND TRACKED", (12, 82),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1
                )
            else:
                cv2.putText(
                    preview, "RIGHT HAND NOT TRACKED", (12, 82),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1
                )

            cv2.imshow("Phase 3 Dataset Recorder", preview)
            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), ord("Q")):
                break

            if ord("1") <= key <= ord("9"):
                index = key - ord("1")
                if index < len(ALL_CLASSES):
                    selected_label = ALL_CLASSES[index]
                    print(f"Selected label: {selected_label}")

            if key != 32:  # SPACE
                continue

            print(
                f"\nRecording {selected_label} in "
                f"{COUNTDOWN_SECONDS} seconds..."
            )

            countdown_end = time.monotonic() + COUNTDOWN_SECONDS
            while time.monotonic() < countdown_end:
                packet = camera.read()
                if packet is None:
                    continue
                frame, _, _ = packet
                remaining = max(
                    1, int(countdown_end - time.monotonic()) + 1
                )
                cv2.putText(
                    frame, f"GET READY: {remaining}", (30, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3
                )
                cv2.imshow("Phase 3 Dataset Recorder", frame)
                if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                    return

            rows = []
            capture_start = None
            capture_end = time.monotonic() + CAPTURE_SECONDS

            while time.monotonic() < capture_end:
                packet = camera.read()
                if packet is None:
                    continue

                frame, frame_time, frame_index = packet
                if capture_start is None:
                    capture_start = frame_time

                hand = tracker.process(frame, frame_time)

                if hand is None:
                    points = np.zeros((21, 3), dtype=np.float32)
                    present = 0
                else:
                    points = hand.landmarks.copy()
                    present = 1

                rows.append((frame_time, points, present))

                cv2.putText(
                    frame, f"RECORDING: {selected_label}", (15, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2
                )
                cv2.imshow("Phase 3 Dataset Recorder", frame)
                if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                    return

            if len(rows) < 8:
                print("Rejected: too few camera frames. Try again.")
                continue

            tracked_frames = sum(row[2] for row in rows)
            if selected_label != NON_COMMAND and tracked_frames < MIN_TRACKED_FRAMES:
                print(
                    f"Rejected: only {tracked_frames} tracked frames. "
                    "Keep your right hand visible and try again."
                )
                continue

            landmarks, present, timestamps = resample_clip(
                rows, capture_start
            )

            clip_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            path = output_dir / f"{clip_id}_{selected_label}.npz"

            metadata = {
                "participant_id": args.participant,
                "session_id": args.session,
                "clip_id": clip_id,
                "label": selected_label,
                "context": args.context,
                "spoken_command": args.spoken_command,
                "notes": args.notes,
                "raw_frame_count": len(rows),
                "tracked_frame_count": tracked_frames,
                "capture_seconds": CAPTURE_SECONDS,
                "sequence_frames": SEQUENCE_FRAMES,
                "num_landmarks": 21,
                "camera_resolution": camera_resolution,
                "hand": "right",
                "created_at": datetime.now().isoformat(timespec="seconds"),
            }

            np.savez_compressed(
                path,
                landmarks=landmarks,
                hand_present=present,
                timestamps=timestamps,
                metadata_json=np.asarray(json.dumps(metadata)),
            )

            saved_count += 1
            print(
                f"Saved {path} | tracked {tracked_frames}/{len(rows)} "
                f"raw frames | clip shape {landmarks.shape}"
            )

    finally:
        if tracker is not None:
            tracker.close()
        if camera is not None:
            camera.release()
        cv2.destroyAllWindows()

    print(f"\nFinished. Saved {saved_count} clips to {output_dir}")


if __name__ == "__main__":
    main()
