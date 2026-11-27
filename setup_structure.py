"""Phase 0, Step 2: create the project folder structure.

Run once from the project folder (works on Windows and macOS):
    python setup_structure.py

Safe to run again: it never overwrites existing files.
If vocabulary.py sits next to this script, it is moved into canvas_app/common/.
"""
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# Python packages (each gets an empty __init__.py)
PACKAGES = [
    "canvas_app",
    "canvas_app/common",      # camera helper, frame packet, config, vocabulary
    "canvas_app/perception",  # hands, face (head direction), speech
    "canvas_app/gating",      # engagement gesture, rule gate, learned gate
    "canvas_app/scoring",     # friction, adaptive weights, scoring engine
    "canvas_app/canvas",      # shapes, rendering, command execution
    "canvas_app/eventlog",    # event logging (not named 'logging': clashes with Python's)
    "canvas_app/evaluation",  # baselines, metrics, plots
]

# Plain folders (data, models and logs are ignored by Git)
FOLDERS = [
    "data/clips",             # labelled gesture clips
    "data/nocommand",         # ordinary, non-command movement
    "data/conflict_trials",   # voice-vs-gesture conflict trials for the weight network
    "models",                 # vosk model and trained .pt files
    "logs",                   # event logs from live sessions
    "scripts",                # recording, training and analysis scripts
    "results",                # tables and plots for the report
]


def main():
    for pkg in PACKAGES:
        folder = ROOT / pkg
        folder.mkdir(parents=True, exist_ok=True)
        init_file = folder / "__init__.py"
        if not init_file.exists():
            init_file.write_text("", encoding="utf-8")

    for name in FOLDERS:
        (ROOT / name).mkdir(parents=True, exist_ok=True)

    vocab_source = ROOT / "vocabulary.py"
    vocab_target = ROOT / "canvas_app" / "common" / "vocabulary.py"
    if vocab_source.exists() and not vocab_target.exists():
        shutil.move(str(vocab_source), str(vocab_target))
        print("Moved vocabulary.py into canvas_app/common/")

    print("Project structure ready:")
    for pkg in PACKAGES:
        print(f"  {pkg}/")
    for name in FOLDERS:
        print(f"  {name}/")


if __name__ == "__main__":
    main()
