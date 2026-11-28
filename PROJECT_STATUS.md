# PROJECT_STATUS.md
<!-- Last updated: 2026-11-28 · Update before every commit · Owner approval required -->

> [!IMPORTANT]
> This is the single authoritative project-continuity record.
> Read it before modifying project code.
> Update it at the end of every development session.
> Do not commit or push changes without the owner's approval.

---

## 1. Project Identity

**Full title (authoritative title from synopsis):**

> Learned Multimodal Intent Resolution for a Live Digital Canvas: Gating Unintended Activations and Resolving Voice–Gesture Conflicts on a Commodity Webcam

**Short name:** Live Interactive Motion/Vision

**Repository:** `Pavankumar202/live-interactive-motion-vision`
**Local folder:** `~/Desktop/canvas-project`
**Branch:** `main`
**Remote:** `https://github.com/Pavankumar202/live-interactive-motion-vision.git`

### 1.1 Synopsis requirements

The following are the project's intended research objectives. Completing a working prototype does not automatically mean these research objectives have been achieved.

1. **Temporal gesture intent gating:** Distinguish intentional commands from incidental hand movements using a temporal model. Include a non-command class to reject unintended activations.
2. **Head-orientation and engagement cues:** Use head yaw and pitch as attention/engagement proxies. This is head-orientation estimation, not actual eye-gaze tracking.
3. **Speech recognition:** Recognise a restricted spoken vocabulary.
4. **Spoken confirmation:** Require spoken confirmation before destructive actions execute.
5. **Multimodal conflict resolution:** Resolve disagreements between speech, gestures and head-orientation cues through a principled mechanism.
6. **Learned adaptive modality weights:** Learn how much to trust each modality under different conditions. Fixed rules alone do not satisfy this objective.
7. **Spatial friction:** Prefer nearby intended targets while accounting for ambiguity between closely spaced objects.
8. **Clarification and abstention:** Ask for clarification or abstain when intent is uncertain.
9. **Commodity hardware:** Run the pipeline in real time using a standard laptop webcam, without requiring a depth sensor or dedicated GPU.
10. **Evaluation:** Compare the proposed system against baselines using measurable performance metrics.

> [!WARNING]
> The current live gesture detector is a rule-based prototype. It is not the trained temporal intent-gating model required by the synopsis. Do not claim that learned intent gating, learned modality weights or full multimodal conflict resolution are complete.

### 1.2 Current implementation choices

These are implementation decisions, not necessarily requirements stated verbatim in the synopsis.

| Choice | Current implementation |
|---|---|
| Programming language | Python |
| Computer vision | OpenCV and MediaPipe |
| Hand tracking | MediaPipe Hands |
| Head orientation | MediaPipe Face Landmarker |
| Speech recognition | Vosk, offline |
| ML framework | PyTorch installed; learned gesture model not yet implemented |
| Webcam resolution | 640 × 480 |
| Camera target | 30 FPS |
| Supported hand | Right hand |
| Gesture vocabulary | 8 gesture classes plus `none` |
| Planned temporal window | 32 frames |
| Planned temporal model | 1D-CNN; architecture may be revisited |
| Canvas coordinates | Normalised coordinates |
| Current gesture detector | Rule-based Peace and Loop prototype |

### 1.3 Frozen gesture vocabulary and command mapping

The gesture names and mappings were confirmed by the owner on 2026-11-27. Do not change them without explicit owner approval.

| Index | Class | Gesture | Intended role |
|---|---|---|---|
| 0 | `point` | Index finger pointing | Target selection |
| 1 | `pinch_drag` | Thumb and index finger pinched | Move |
| 2 | `swipe_down` | Quick downward movement | Delete |
| 3 | `peace` | Index and middle fingers extended | Create |
| 4 | `loop` | Index fingertip draws a circle in the air | Change colour |
| 5 | `swipe_left` | Quick leftward movement | Undo |
| 6 | `fist` | Closed fist | Clear |
| 7 | `wave` | Open palm waved side to side | Engagement toggle |
| 8 | `none` | Other movements | Non-command class |

The frozen command mapping in `canvas_app/common/vocabulary.py` is:

```python
GESTURE_TO_COMMAND = {
    "pinch_drag": "move",
    "swipe_down": "delete",
    "peace": "create",
    "loop": "color",
    "swipe_left": "undo",
    "fist": "clear",
}
```

- `point` supplies a target; it does not execute a command.
- `wave` is intended to toggle engagement.
- `peace` → `create` is owner-confirmed.
- `loop` → `color` is owner-confirmed.
- `clear` requires spoken confirmation.
- Gesture-only `delete` requires spoken confirmation.

**Voice vocabulary:** `delete`, `move`, `color`, `create`, `undo`, `clear`.

**Synonyms:** `remove` → `delete`, `make`/`add` → `create`, `paint` → `color`.

### 1.4 Proposed data collection targets

These are planning targets, not verified synopsis requirements:

- Approximately 25 clips per gesture class per participant.
- Approximately 10 minutes of non-command movement per participant.
- Split data by participant. Keep test participants entirely out of training and validation.

---

## 2. Development Environment

### Verified macOS environment

| Component | Verified value |
|---|---|
| OS | macOS 27.0.1 |
| Hardware | Apple Silicon MacBook |
| Python | 3.11.18 |
| NumPy | 1.26.4 |
| OpenCV | 4.10.0 |
| MediaPipe | 0.10.14 |
| PyTorch | 2.15.0 |
| Vosk | 0.3.44 |
| sounddevice | 0.5.6 |
| Camera backend | `cv2.CAP_AVFOUNDATION` |
| Virtual environment | `.venv/` |
| Speech model | `models/vosk-model-small-en-us-0.15/` |

The Vosk model and virtual environment are local assets and are excluded from Git.

### Windows compatibility

Windows 10/11 compatibility has not yet been verified by an actual run. The code contains a DirectShow camera backend (`cv2.CAP_DSHOW`), but a Windows environment test is still required.

---

## 3. Project Roadmap

| Phase | Scope | Current status |
|---|---|---|
| Phase 0 | Environment and repository setup | ✅ Complete — `15a7f12` |
| Phase 1 | Webcam, hand tracking, head orientation and speech perception | ✅ Implemented and committed — `289256f` |
| Phase 2 | Interactive canvas and initial gesture-to-canvas actions | 🟡 Functionally tested; final regression, status update and commit pending |
| Phase 3 | Gesture dataset collection | ⬜ Not started |
| Phase 4 | Learned temporal intent gating and engagement gating | ⬜ Not started |
| Phase 5 | Voice command interpretation and spoken confirmation | ⬜ Not started |
| Phase 6 | Multimodal conflict resolution, adaptive weights, spatial friction and abstention | ⬜ Not started |
| Phase 7 | Baseline comparisons and formal evaluation | ⬜ Not started |

**Important:** Phase 2 provides a working interaction prototype. It does not complete the project's research objectives for learned intent recognition or multimodal conflict resolution.

---

## 4. Completed Work

### Phase 0 — Environment and project setup

**Status: Complete**

Commit: `15a7f12`

Completed:
- Repository and project structure.
- Python environment and dependency setup.
- Gesture vocabulary and command mapping.
- Environment and camera test scripts.
- Requirements and Git ignore configuration.

### Phase 1 — Perception foundation

**Status: Implemented and committed**

Commit: `289256f`

Implemented:
- Cross-platform camera helper with threaded capture.
- Centralised tracking configuration.
- Frame and perception data-transfer structures.
- MediaPipe hand tracking.
- Right-hand selection and cursor mapping.
- One Euro cursor smoothing.
- Pointing ray calculation.
- Face Landmarker and head yaw/pitch estimation.
- Offline Vosk speech listener.
- Integrated live perception demo.
- Performance instrumentation.

Important distinction:
- Head orientation is an approximation of attention, not eye-gaze tracking.
- Speech recognition currently delivers recognised word events. Full command interpretation and confirmation are later-phase responsibilities.

### Phase 2 — Live digital canvas

**Status: Functionally tested; final regression and commit pending**

Base commit: `75cec58` — `Complete Phase 2 digital canvas foundation`

Implemented:
- Canvas engine and object model.
- Circle, square and triangle creation.
- Object selection and movement.
- Object recolouring.
- Delete, clear and undo operations.
- Canvas rendering.
- Mouse interaction integrated with the live webcam demo.
- Hand cursor mapped to the canvas.
- Pinch-to-select and drag interaction.
- Initial Peace and Loop gesture detection.

#### Verified interaction behaviour

| Interaction | Result |
|---|---|
| Mouse single-click creation | ✅ Verified |
| Circle, square and triangle selection | ✅ Verified |
| Mouse object selection and movement | ✅ Verified |
| Mouse delete, clear and undo | ✅ Verified in canvas demo |
| Hand cursor movement | ✅ Verified |
| Pinch to select an object | ✅ Verified |
| Pinch-drag movement | ✅ User confirmed smooth movement |
| Pinch release | ✅ Improved with release threshold and frame confirmation |
| Peace → Create | ✅ Verified; user deliberately performed three separate Peace gestures |
| Loop → Change colour | ✅ Verified at least once; runtime printed `LOOP -> COLOR` |
| Live camera and canvas performance | ✅ Approximately 30 FPS in informal runs |

#### Current gesture detector limitations

- `canvas_app/perception/gestures.py` is a rule-based prototype.
- Peace uses finger landmark geometry and stability/latch logic.
- Loop uses index fingertip movement history and circular-path checks.
- These rules are useful for the current interaction demo, but they are not a substitute for the trained temporal model.
- The Loop gesture has been observed to trigger a colour change, but it still needs a focused repeatability test.
- The full eight-class vocabulary is not yet recognised by a trained model.

#### Current pinch interaction settings

The live demo currently uses:

```python
PINCH_START = 0.32
PINCH_RELEASE = 1.0
RELEASE_CONFIRM_FRAMES = 8
```

These are empirical prototype thresholds, not trained or formally validated values. Do not tune them without a specific observed problem and a controlled test.

---

## 5. Source File Responsibilities

All paths are relative to `~/Desktop/canvas-project/`.

| File | Responsibility |
|---|---|
| `canvas_app/common/camera.py` | Camera capture, platform-specific camera backend and threaded frame handling |
| `canvas_app/common/config.py` | Central tracking configuration |
| `canvas_app/common/packet.py` | `PointingRay`, `HandState`, `WordEvent` and `FramePacket` data structures |
| `canvas_app/common/vocabulary.py` | Frozen gesture classes, mappings and voice vocabulary |
| `canvas_app/perception/hands.py` | MediaPipe hand tracking, cursor mapping and smoothing |
| `canvas_app/perception/face.py` | Face landmarks and approximate head-orientation estimation |
| `canvas_app/perception/speech.py` | Offline Vosk speech recognition and word events |
| `canvas_app/perception/gestures.py` | Current rule-based Peace and Loop gesture detector; staged for the Phase 2 commit |
| `canvas_app/canvas/engine.py` | Canvas objects, selection, movement, colour, delete, clear, undo and rendering |
| `canvas_app/canvas/demo.py` | Standalone mouse-controlled canvas demonstration |
| `canvas_app/demo_cursor.py` | Integrated live webcam, perception, canvas, mouse and gesture interaction |
| `models/face_landmarker.task` | MediaPipe Face Landmarker model asset; excluded from Git |
| `models/vosk-model-small-en-us-0.15/` | Offline speech model; excluded from Git |
| `PROJECT_STATUS.md` | Authoritative project status and continuity document |

---

## 6. Performance Observations

> [!CAUTION]
> These are informal observations from interactive runs on the development Mac. They are not controlled benchmarks and must not be presented as formal evaluation results.

Observed during integrated live runs:

- Approximately 29.5–30.4 FPS in typical runs.
- Hand tracking generally operated at approximately 8–13 ms per inference.
- Face processing generally operated at approximately 4.7–5.9 ms per inference.
- Canvas rendering generally operated at approximately 1.4–1.6 ms in the integrated demo.
- Skipped frames were generally zero in steady-state windows.
- Speech queue overflow was zero in the observed runs.
- Speech listener reported no runtime error in the observed runs.

These measurements depend on scene conditions, camera behaviour and CPU load. Formal latency and reliability measurements belong in Phase 7.

---

## 7. Planned Evaluation

No formal evaluation has been completed yet.

### Metrics

1. **False activations per minute:** Unintended commands caused by ordinary movement.
2. **Wrong-target rate:** Commands applied to the wrong canvas object.
3. **Command success rate:** Percentage of intentional commands correctly executed.
4. **End-to-end latency:** Time from intent onset to the canvas update.

### Baseline comparisons

**Stage 1 — Intent gating**
- Immediate execution without temporal gating.
- Persistence/cooldown rule-based baseline.
- Proposed learned temporal intent-gating model.

**Stage 2 — Multimodal conflict resolution**
- Fixed speech-over-gesture priority baseline.
- Proposed learned adaptive modality-weighting approach.

Evaluation must use participant-separated data. Results must report the actual participant count, sample count, test conditions and limitations.

---

## 8. Known Limitations and Outstanding Work

| Item | Status |
|---|---|
| Windows compatibility | Not tested |
| Formal gesture dataset | Not collected |
| Trained temporal gesture classifier | Not implemented |
| Non-command class learned rejection | Not implemented |
| Head-orientation engagement gating | Not implemented |
| Full eight-class gesture recognition | Not implemented |
| Spoken confirmation protocol | Not implemented |
| Voice-command execution and conflict handling | Not implemented |
| Learned adaptive modality weights | Not implemented |
| Spatial friction | Not implemented |
| Clarification and abstention logic | Not implemented |
| Formal baseline evaluation | Not performed |

The current live demo should be described as a working interaction prototype, not as the completed learned multimodal system.

---

## 9. Current Git State

### Latest committed revision

```text
75cec58 (HEAD -> main, origin/main, origin/HEAD)
Complete Phase 2 digital canvas foundation
```

This commit contains:
- `canvas_app/canvas/demo.py`
- `canvas_app/canvas/engine.py`
- `canvas_app/demo_cursor.py`

The current local working tree has additional Phase 2 changes that have not been committed.

### Current Git state

- `PROJECT_STATUS.md` — corrected project status and continuity record.
- `canvas_app/demo_cursor.py` — Phase 2 live interaction updates.
- `canvas_app/perception/gestures.py` — Phase 2 Peace and Loop detector.

Untracked and excluded: `PROJECT_STATUS.md.pre_phase2_update`, `backups/`, `canvas_app/demo_cursor_phase2_backup.py`, `place_files.py`, `test_face.py`, `test_face_landmarker.py`, `test_speech.py`.

### Validation already performed on the current changes

```bash
.venv/bin/python -m py_compile \
  canvas_app/demo_cursor.py \
  canvas_app/perception/gestures.py \
  canvas_app/canvas/engine.py

git diff --check
```

Both commands completed without reported errors.

### Git safety rules

- Do not commit `backups/`.
- Do not commit `canvas_app/demo_cursor_phase2_backup.py`.
- Do not commit temporary test scripts unless the owner explicitly approves.
- Do not stage unrelated files.
- Review the complete diff before staging.
- Do not commit or push without owner approval.

---

---

## 10. Immediate Next Steps

### Phase 3 — Gesture dataset preparation

1. Define a recording schema using the frozen class indices 0–8.
2. Build a tool to record labelled hand-landmark sequences.
3. Collect all eight gesture classes and ordinary non-command movements for `none`.
4. Check labels, sample counts and recording quality.
5. Split data by participant, keeping test participants out of training and validation.
6. Begin temporal-model development only after inspecting the dataset.

Do not change the frozen gesture vocabulary or command mapping without owner approval.
