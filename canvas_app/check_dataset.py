"""Read-only sanity check of gesture clips in data/gesture_dataset.

Writes diagnostic outputs only to results/:
    dataset_check_clips.csv
    dataset_check_motion.png

Run from the project folder:
    python -m canvas_app.check_dataset
    python -m canvas_app.check_dataset --data data/gesture_dataset
    python -m canvas_app.check_dataset --same-person P01,P02

Important audit notes:
- Historical clip metadata does not record the actual delivered camera
  resolution (640x480 is requested, but actual capture dimensions are
  unavailable). This script uses normalized landmark coordinates directly
  and does not assume 4:3 or substitute another aspect ratio.
- Movement magnitudes and speed estimates are affected by nearest-timestamp
  resampling to 32 frames and unknown actual capture dimensions.
- Original source frames and indices were not retained, so consecutive
  identical landmark samples can only be flagged as possible repeated samples.
- All gesture heuristics are review suggestions only; this script never
  automatically relabels, modifies, or deletes any dataset clip.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

# Expected clip dimensions and schema
EXPECTED_SEQUENCE_FRAMES = 32
EXPECTED_NUM_LANDMARKS = 21
REQUIRED_KEYS = ("landmarks", "hand_present", "timestamps", "metadata_json")
CANONICAL_LABELS = (
    "point",
    "pinch_drag",
    "swipe_down",
    "peace",
    "loop",
    "swipe_left",
    "fist",
    "wave",
    "none",
)

# MediaPipe landmark IDs
WRIST, THUMB_TIP, INDEX_MCP, INDEX_TIP, PINKY_MCP = 0, 4, 5, 8, 17
FINGERS = {
    "index": (6, 8),
    "middle": (10, 12),
    "ring": (14, 16),
    "pinky": (18, 20),
}

# Heuristic thresholds for manual review suggestions (not automatic rejection)
EXTENDED_RATIO = 1.15
SWIPE_MIN_MOVE = 0.8
WAVE_MIN_REVERSALS = 2
WAVE_MIN_RANGE = 0.8
LOOP_MIN_ANGLE = 270.0
PINCH_MAX_RATIO = 0.5
MIN_TRACKED = 10


def _to_optional_int(value: object) -> Optional[int]:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, np.integer)):
        return int(value)
    return None


def load_meta(archive) -> Dict:
    """Parse and validate top-level metadata_json structure."""
    if "metadata_json" not in archive:
        raise ValueError("missing metadata_json")

    raw = archive["metadata_json"]
    value = raw.item() if getattr(raw, "shape", None) == () else raw

    if isinstance(value, bytes):
        value = value.decode("utf-8")

    metadata = json.loads(str(value))
    if not isinstance(metadata, dict):
        raise ValueError("metadata_json must contain a JSON object")

    return metadata


def validate_and_extract(
    path: Path,
    archive,
) -> Tuple[Dict, Dict]:
    """Validate array shapes, finite values, timestamps, and metadata consistency.

    Returns (metadata, integrity_info). Raises ValueError on malformed array data.
    """
    missing_keys = [key for key in REQUIRED_KEYS if key not in archive]
    if missing_keys:
        raise ValueError(f"missing archive keys: {', '.join(missing_keys)}")

    meta = load_meta(archive)
    landmarks = np.asarray(archive["landmarks"])
    present = np.asarray(archive["hand_present"])
    times = np.asarray(archive["timestamps"])

    if landmarks.shape != (EXPECTED_SEQUENCE_FRAMES, EXPECTED_NUM_LANDMARKS, 3):
        raise ValueError(f"unexpected landmarks shape: {landmarks.shape}")
    if present.shape != (EXPECTED_SEQUENCE_FRAMES,):
        raise ValueError(f"unexpected hand_present shape: {present.shape}")
    if times.shape != (EXPECTED_SEQUENCE_FRAMES,):
        raise ValueError(f"unexpected timestamps shape: {times.shape}")

    if not np.isfinite(landmarks).all():
        raise ValueError("non-finite landmark values")
    if not np.isfinite(present).all():
        raise ValueError("non-finite hand_present values")
    if not np.isfinite(times).all():
        raise ValueError("non-finite timestamp values")

    timestamps_f = times.astype(np.float64)
    dt_all = np.diff(timestamps_f)
    timestamps_monotonic = bool(np.all(dt_all >= 0.0))
    if not timestamps_monotonic:
        raise ValueError("timestamps are not monotonically non-decreasing")

    if not np.all((present == 0) | (present == 1)):
        raise ValueError("hand_present contains values outside {0, 1}")

    present_mask = present > 0
    zero_present_nonzero_lm = bool(
        np.any((~present_mask) & np.any(landmarks != 0.0, axis=(1, 2)))
    )
    if zero_present_nonzero_lm:
        raise ValueError("hand_present==0 frames contain non-zero landmarks")

    resampled_tracked = int(np.sum(present_mask))
    raw_frame_count = _to_optional_int(meta.get("raw_frame_count"))
    meta_tracked = _to_optional_int(meta.get("tracked_frame_count"))
    meta_seq_frames = _to_optional_int(meta.get("sequence_frames"))
    meta_num_lm = _to_optional_int(meta.get("num_landmarks"))

    mismatch_notes: List[str] = []
    structural_metadata_errors: List[str] = []

    if not str(meta.get("participant_id", "")).strip():
        structural_metadata_errors.append("missing participant_id")
    label = str(meta.get("label", "")).strip()
    if label not in CANONICAL_LABELS:
        structural_metadata_errors.append(f"unexpected label {label!r}")
    elif not path.stem.endswith(f"_{label}"):
        structural_metadata_errors.append(
            f"filename stem {path.stem!r} does not match label {label!r}"
        )

    if meta_seq_frames != EXPECTED_SEQUENCE_FRAMES:
        structural_metadata_errors.append(
            f"metadata sequence_frames={meta.get('sequence_frames')!r} != {EXPECTED_SEQUENCE_FRAMES}"
        )
    if meta_num_lm != EXPECTED_NUM_LANDMARKS:
        structural_metadata_errors.append(
            f"metadata num_landmarks={meta.get('num_landmarks')!r} != {EXPECTED_NUM_LANDMARKS}"
        )

    if raw_frame_count is None or raw_frame_count <= 0:
        structural_metadata_errors.append(
            f"invalid raw_frame_count={meta.get('raw_frame_count')!r}"
        )

    if meta_tracked is None or meta_tracked < 0:
        structural_metadata_errors.append(
            f"invalid tracked_frame_count={meta.get('tracked_frame_count')!r}"
        )
    else:
        if raw_frame_count is not None and meta_tracked > raw_frame_count:
            structural_metadata_errors.append(
                f"tracked_frame_count ({meta_tracked}) > raw_frame_count ({raw_frame_count})"
            )
        if meta_tracked == 0 and resampled_tracked > 0:
            structural_metadata_errors.append(
                f"tracked_frame_count==0 contradicts resampled hand_present=={resampled_tracked}"
            )
        if meta_tracked != resampled_tracked:
            mismatch_notes.append(
                f"meta tracked_frame_count={meta_tracked} (raw) != "
                f"resampled hand_present={resampled_tracked}/32"
            )

    # Consecutive identical tracked samples (may occur when nearest-timestamp
    # resampling repeats a sample across adjacent target grid times).
    adj_both_tracked = present_mask[1:] & present_mask[:-1]
    adj_identical = np.all(landmarks[1:] == landmarks[:-1], axis=(1, 2))
    possible_repeated_samples = int(np.sum(adj_both_tracked & adj_identical))

    # Count zero-delta timestamps if any exist across all 32 entries.
    duplicate_timestamps = int(np.sum(dt_all == 0.0))

    if structural_metadata_errors:
        raise ValueError("; ".join(structural_metadata_errors))

    integrity = {
        "raw_frame_count": raw_frame_count,
        "meta_tracked_frame_count": meta_tracked,
        "resampled_tracked": resampled_tracked,
        "tracked_count_mismatch": bool(
            meta_tracked is not None and meta_tracked != resampled_tracked
        ),
        "tracked_count_diff": (
            meta_tracked - resampled_tracked
            if meta_tracked is not None
            else None
        ),
        "metadata_mismatch": "; ".join(mismatch_notes),
        "possible_repeated_samples": possible_repeated_samples,
        "duplicate_timestamps": duplicate_timestamps,
        "timestamps_monotonic": timestamps_monotonic,
    }
    return meta, integrity


def clip_features(
    landmarks: np.ndarray,
    present: np.ndarray,
    times: np.ndarray,
) -> Dict:
    """Compute normalized-coordinate diagnostics without assuming an aspect ratio."""
    idx = np.flatnonzero(present > 0)
    out: Dict = {"resampled_tracked": int(len(idx))}

    if len(idx) < 6:
        return out

    # Use raw normalized (x, y) coordinates directly because actual capture
    # dimensions are not recorded in historical clip metadata.
    pts = landmarks[idx][:, :, :2].astype(np.float64)
    t = times[idx].astype(np.float64)

    palm = float(
        np.median(
            np.linalg.norm(pts[:, INDEX_MCP] - pts[:, PINKY_MCP], axis=1)
        )
    )
    palm = max(palm, 1e-6)

    wrist = pts[:, WRIST]
    k = max(2, min(5, len(idx) // 3))
    move = (wrist[-k:].mean(axis=0) - wrist[:k].mean(axis=0)) / palm

    steps = np.diff(wrist, axis=0)
    dt = np.maximum(np.diff(t), 1e-3)
    speed = np.linalg.norm(steps, axis=1) / dt / palm

    # Horizontal direction reversals
    sx = np.convolve(wrist[:, 0], np.ones(3) / 3.0, mode="valid")
    dx = np.diff(sx)
    dx = dx[np.abs(dx) > 0.03 * palm]
    reversals = (
        int(np.sum(np.sign(dx[1:]) != np.sign(dx[:-1])))
        if len(dx) > 1
        else 0
    )

    # Index fingertip circular-motion diagnostics
    tip = pts[:, INDEX_TIP]
    centre = tip.mean(axis=0)
    angles = np.unwrap(
        np.arctan2(tip[:, 1] - centre[1], tip[:, 0] - centre[0])
    )
    loop_angle = float(abs(math.degrees(angles[-1] - angles[0])))
    extent = float(max(np.ptp(tip[:, 0]), np.ptp(tip[:, 1])))
    loop_closure = float(
        np.linalg.norm(tip[-1] - tip[0]) / max(extent, 1e-6)
    )

    # Finger extension estimates
    ext = {}
    for name, (pip, tp) in FINGERS.items():
        d_tip = np.linalg.norm(pts[:, tp] - wrist, axis=1)
        d_pip = np.linalg.norm(pts[:, pip] - wrist, axis=1)
        ext[name] = bool(
            np.median(d_tip / np.maximum(d_pip, 1e-6)) > EXTENDED_RATIO
        )

    pinch = (
        np.linalg.norm(pts[:, THUMB_TIP] - pts[:, INDEX_TIP], axis=1) / palm
    )

    out.update({
        "palm_w": palm,
        "dx_norm": float(move[0]),
        "dy_norm": float(move[1]),
        "path": float(np.sum(np.linalg.norm(steps, axis=1)) / palm),
        "peak_speed": float(np.percentile(speed, 95)) if len(speed) else 0.0,
        "x_reversals": reversals,
        "x_range": float(np.ptp(wrist[:, 0]) / palm),
        "loop_angle": loop_angle,
        "loop_closure": loop_closure,
        "index_ext": ext["index"],
        "middle_ext": ext["middle"],
        "ring_ext": ext["ring"],
        "pinky_ext": ext["pinky"],
        "n_ext": int(sum(ext.values())),
        "pinch_p10": float(np.percentile(pinch, 10)),
    })
    return out


def review_suggestion(label: str, f: Dict) -> str:
    """Return a heuristic review note (suggestion only, never label rejection)."""
    if label == "none":
        return ""

    if f["resampled_tracked"] < MIN_TRACKED:
        return f"low resampled tracked frames ({f['resampled_tracked']}/32)"

    dx, dy = f["dx_norm"], f["dy_norm"]

    if label == "point":
        if not f["index_ext"]:
            return "index finger not clearly extended"
        if f["middle_ext"] or f["ring_ext"] or f["pinky_ext"]:
            return "other fingers also extended"

    elif label == "peace":
        if not (f["index_ext"] and f["middle_ext"]):
            return "index and middle not both extended"
        if f["ring_ext"] or f["pinky_ext"]:
            return "ring/pinky also extended"

    elif label == "fist":
        if f["n_ext"] >= 2:
            return f"{f['n_ext']} fingers extended"

    elif label == "pinch_drag":
        if f["pinch_p10"] > PINCH_MAX_RATIO:
            return (
                f"wide pinch distance "
                f"(closest {f['pinch_p10']:.2f} norm. palm widths)"
            )

    elif label == "swipe_down":
        if dy < SWIPE_MIN_MOVE or abs(dx) > dy:
            return (
                f"weak downward move "
                f"(dx {dx:+.2f}, dy {dy:+.2f})"
            )

    elif label == "swipe_left":
        # Direction is reported for manual review only.
        # Do not flag based on an unverified participant convention.
        pass

    elif label == "wave":
        if (
            f["x_reversals"] < WAVE_MIN_REVERSALS
            or f["x_range"] < WAVE_MIN_RANGE
        ):
            return (
                f"few horizontal reversals/range "
                f"({f['x_reversals']} reversals, range {f['x_range']:.2f})"
            )

    elif label == "loop":
        if f["loop_angle"] < LOOP_MIN_ANGLE:
            return f"index tip rotation only {f['loop_angle']:.0f} degrees"

    return ""


def parse_groups(spec: str) -> Dict[str, str]:
    groups: Dict[str, str] = {}
    for part in spec.split(";"):
        ids = [p.strip() for p in part.split(",") if p.strip()]
        for pid in ids:
            groups[pid] = "+".join(ids)
    return groups


def analyse(data_dir: Path, groups: Dict[str, str]) -> List[Dict]:
    rows: List[Dict] = []

    for path in sorted(data_dir.rglob("*.npz")):
        rel_path = str(path.relative_to(data_dir))
        try:
            with np.load(path, allow_pickle=False) as archive:
                meta, integrity = validate_and_extract(path, archive)
                features = clip_features(
                    np.asarray(archive["landmarks"]),
                    np.asarray(archive["hand_present"]),
                    np.asarray(archive["timestamps"]),
                )
        except Exception as exc:  # noqa: BLE001
            # Never crash the full audit on a malformed clip; record and continue.
            pid_guess = path.parts[-3] if len(path.parts) >= 3 else "?"
            sess_guess = path.parts[-2] if len(path.parts) >= 2 else "?"
            rows.append({
                "file": rel_path,
                "participant": pid_guess,
                "session": sess_guess,
                "group": groups.get(pid_guess, pid_guess),
                "label": "?",
                "context": "?",
                "integrity_error": f"{type(exc).__name__}: {exc}",
                "review_flag": "",
            })
            continue

        pid = str(meta.get("participant_id", "?"))
        label = str(meta.get("label", "?"))

        row: Dict = {
            "file": rel_path,
            "participant": pid,
            "session": meta.get("session_id", "?"),
            "group": groups.get(pid, pid),
            "label": label,
            "context": meta.get("context", "?"),
            "integrity_error": "",
        }
        row.update(integrity)
        row.update(features)
        row["review_flag"] = review_suggestion(label, features)
        rows.append(row)

    return rows


def med(values: List[float]) -> str:
    return f"{float(np.median(values)):6.2f}" if values else "     -"


def print_report(rows: List[Dict]) -> None:
    malformed = [r for r in rows if r["integrity_error"]]
    valid_rows = [r for r in rows if not r["integrity_error"]]

    raw_participants = sorted({r["participant"] for r in valid_rows})
    groups = sorted({r["group"] for r in valid_rows})

    print(
        f"\nScanned {len(rows)} .npz files | Valid clips: {len(valid_rows)} | "
        f"Malformed clips (integrity errors): {len(malformed)}"
    )
    print(
        f"Independent participants: {len(groups)} ({', '.join(groups)}) "
        f"[from {len(raw_participants)} participant IDs: {', '.join(raw_participants)}]"
    )

    print(
        "\nPer class and independent participant (normalized landmark coords; "
        "medians over valid clips with >=6 resampled tracked frames):\n"
        "  n = clips | rev = heuristic review flags | "
        "dx, dy = net wrist move (norm. palm widths, + = right / down) | "
        "speed = 95th pct speed (palm widths/s) | ext = fingers extended"
    )
    print(
        f"{'class':<11}{'indep_part':<12}{'n':>4}{'rev':>5}   "
        f"{'dx':>6}{'dy':>7}{'speed':>7}{'ext':>6}"
    )

    for label in CANONICAL_LABELS:
        any_group = False
        for group in groups:
            sub = [
                r
                for r in valid_rows
                if r["label"] == label and r["group"] == group
            ]
            if not sub:
                continue
            any_group = True
            tracked = [r for r in sub if "dx_norm" in r]
            flagged = sum(1 for r in sub if r["review_flag"])

            print(
                f"{label:<11}{group:<12}{len(sub):>4}{flagged:>5}   "
                f"{med([r['dx_norm'] for r in tracked])}"
                f"{med([r['dy_norm'] for r in tracked])}"
                f"{med([r['peak_speed'] for r in tracked])}"
                f"{med([float(r['n_ext']) for r in tracked])}"
            )
        if any_group:
            print()

    # ---- Separate Data Integrity vs Metadata Mismatches vs Resampling vs Review Flags ----
    print("=== DATA INTEGRITY & METADATA SUMMARY ===")
    print(f"Malformed clips (load/shape/finite/timestamp/schema errors): {len(malformed)}")
    for item in malformed[:20]:
        print(f"  - {item['file']}: {item['integrity_error']}")
    if len(malformed) > 20:
        print(f"  ... ({len(malformed) - 20} more malformed clips; see CSV)")

    raw_counts = [
        r["raw_frame_count"]
        for r in valid_rows
        if r.get("raw_frame_count") is not None
    ]
    meta_tracked_counts = [
        r["meta_tracked_frame_count"]
        for r in valid_rows
        if r.get("meta_tracked_frame_count") is not None
    ]
    resamp_counts = [r["resampled_tracked"] for r in valid_rows]

    if raw_counts:
        print(
            f"Raw capture frame count (pre-resampling): "
            f"min={min(raw_counts)}, median={int(np.median(raw_counts))}, max={max(raw_counts)}"
        )
    if meta_tracked_counts:
        print(
            f"Metadata tracked_frame_count (raw pre-resampling): "
            f"min={min(meta_tracked_counts)}, median={int(np.median(meta_tracked_counts))}, max={max(meta_tracked_counts)}"
        )
    if resamp_counts:
        print(
            f"Resampled hand_present count (32-frame grid): "
            f"min={min(resamp_counts)}, median={int(np.median(resamp_counts))}, max={max(resamp_counts)}"
        )

    mismatches = [r for r in valid_rows if r.get("tracked_count_mismatch")]
    diffs = [abs(r["tracked_count_diff"]) for r in mismatches if r.get("tracked_count_diff") is not None]
    print(
        f"Metadata tracked_frame_count != resampled hand_present count: "
        f"{len(mismatches)}/{len(valid_rows)} clips"
        + (f" (|diff| min={min(diffs)}, max={max(diffs)})" if diffs else "")
    )
    print(
        "  Note: collect_dataset.py stores the raw pre-resampled tracked frame count in\n"
        "  metadata 'tracked_frame_count' (out of ~35-38 raw frames), whereas 'hand_present'\n"
        "  records tracked frames after resampling to 32 frames. Differences are therefore\n"
        "  expected whenever raw_frame_count != 32."
    )

    zero = [r for r in valid_rows if r["resampled_tracked"] == 0]
    low = [r for r in valid_rows if r["resampled_tracked"] < MIN_TRACKED]
    print(
        f"Valid clips with 0 resampled tracked frames: {len(zero)} "
        f"({', '.join(sorted({r['label'] for r in zero})) or '-'})"
    )
    print(
        f"Valid clips with <{MIN_TRACKED} resampled tracked frames, by class: "
        + (
            ", ".join(
                f"{label}={sum(1 for r in low if r['label'] == label)}"
                for label in CANONICAL_LABELS
                if any(r["label"] == label for r in low)
            )
            or "-"
        )
    )

    print("\n=== RESAMPLING & COORDINATE CAVEATS ===")
    rep_clips = [r for r in valid_rows if r.get("possible_repeated_samples", 0) > 0]
    total_rep_pairs = sum(r.get("possible_repeated_samples", 0) for r in valid_rows)
    print(
        f"Clips with consecutive identical tracked landmark samples: "
        f"{len(rep_clips)}/{len(valid_rows)} clips ({total_rep_pairs} adjacent sample pairs)."
    )
    print(
        "  Note: These are possible repeated samples from nearest-timestamp resampling,\n"
        "  not proven duplicate source frames. Original source frames and original frame\n"
        "  indices were not retained in the .npz files and cannot be recovered."
    )
    print(
        "  Coordinate basis: historical clip metadata does not record actual delivered\n"
        "  camera dimensions (640x480 is requested). Diagnostics use normalized landmark\n"
        "  coordinates directly; magnitudes and speed estimates are affected by resampling\n"
        "  to 32 frames and unknown actual capture dimensions."
    )

    print("\n=== HEURISTIC REVIEW FLAGS SUMMARY (SUGGESTIONS ONLY) ===")
    review_flagged = [r for r in valid_rows if r["review_flag"]]
    print(
        f"Total valid clips with heuristic review suggestions: "
        f"{len(review_flagged)}/{len(valid_rows)}"
    )
    by_class = [
        f"{label}={sum(1 for r in review_flagged if r['label'] == label)}"
        for label in CANONICAL_LABELS
        if any(r["label"] == label for r in review_flagged)
    ]
    print("  By class:", ", ".join(by_class) if by_class else "-")
    print(
        "  All review flags are non-destructive suggestions for human inspection;\n"
        "  no clips are relabeled, rejected, or deleted."
    )


def save_outputs(rows: List[Dict], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    fields = [
        "file", "participant", "session", "group", "label", "context",
        "integrity_error", "raw_frame_count", "meta_tracked_frame_count",
        "resampled_tracked", "tracked_count_mismatch", "tracked_count_diff",
        "metadata_mismatch", "possible_repeated_samples",
        "duplicate_timestamps", "timestamps_monotonic", "palm_w",
        "dx_norm", "dy_norm", "path", "peak_speed", "x_reversals", "x_range",
        "loop_angle", "loop_closure", "index_ext", "middle_ext", "ring_ext",
        "pinky_ext", "n_ext", "pinch_p10", "review_flag",
    ]

    csv_path = out_dir / "dataset_check_clips.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=fields, extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved {csv_path}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: skipped the plot")
        return

    valid_rows = [r for r in rows if not r["integrity_error"]]
    labels = [
        label
        for label in CANONICAL_LABELS
        if any(r["label"] == label for r in valid_rows)
    ]
    groups = sorted({r["group"] for r in valid_rows})

    palette = [
        "tab:blue", "tab:red", "tab:green",
        "tab:orange", "tab:purple", "tab:brown",
    ]

    fig, axes = plt.subplots(3, 3, figsize=(12, 11))

    for ax, label in zip(axes.ravel(), labels):
        for i, group in enumerate(groups):
            pts = [
                (r["dx_norm"], r["dy_norm"])
                for r in valid_rows
                if (
                    r["label"] == label
                    and r["group"] == group
                    and "dx_norm" in r
                )
            ]
            if pts:
                xs, ys = zip(*pts)
                ax.scatter(
                    xs, ys, s=14, alpha=0.6,
                    color=palette[i % len(palette)],
                    label=group,
                )

        ax.axhline(0, color="gray", lw=0.5)
        ax.axvline(0, color="gray", lw=0.5)
        ax.invert_yaxis()
        ax.set_title(label)
        ax.set_xlabel("net move x (norm. palm widths, + = right)", fontsize=8)
        ax.set_ylabel("net move y (norm. palm widths, + = down)", fontsize=8)
        if ax.collections:
            ax.legend(fontsize=7)

    for ax in axes.ravel()[len(labels):]:
        ax.axis("off")

    fig.suptitle(
        "Net wrist movement by class and independent participant\n"
        "(Normalized landmark coords; resampled to 32 frames; capture dimensions unknown)"
    )
    fig.tight_layout()

    png = out_dir / "dataset_check_motion.png"
    fig.savefig(png, dpi=110)
    plt.close(fig)
    print(f"Saved {png}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        default=str(ROOT / "data" / "gesture_dataset"),
    )
    parser.add_argument(
        "--same-person",
        default="P01,P02",
        help="Participant IDs that are the same human, e.g. 'P01,P02;P04,P05'",
    )
    parser.add_argument(
        "--out",
        default=str(ROOT / "results"),
    )
    args = parser.parse_args()

    data_dir = Path(args.data).expanduser().resolve()
    out_dir = Path(args.out).expanduser().resolve()

    if not data_dir.is_dir():
        raise SystemExit(f"Dataset folder not found: {data_dir}")

    # Prevent report files from being written inside the dataset.
    if out_dir == data_dir or data_dir in out_dir.parents:
        raise SystemExit(
            "Unsafe output directory: --out cannot be the dataset "
            "folder or any folder inside it."
        )

    rows = analyse(data_dir, parse_groups(args.same_person))
    if not rows:
        raise SystemExit("No .npz clips found.")

    print_report(rows)
    save_outputs(rows, out_dir)

    print("\nAudit complete. Original dataset clips were read only and left untouched.")


if __name__ == "__main__":
    main()
