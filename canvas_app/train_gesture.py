"""Participant-held-out 1D-CNN baseline for hand-gesture recognition."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset

from canvas_app.common.vocabulary import (
    ALL_CLASSES,
    CLASS_TO_INDEX,
    INDEX_TO_CLASS,
    NUM_LANDMARKS,
    SEQUENCE_FRAMES,
)

SEED = 42

# P01 and P02 were recorded by the same person.
# P03 is a different person.
PARTICIPANT_GROUPS = {
    "P01": "person_1",
    "P02": "person_1",
    "P03": "person_2",
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_records(root: Path):
    records = []
    invalid = []

    for path in sorted(root.rglob("*.npz")):
        try:
            with np.load(path, allow_pickle=False) as data:
                landmarks = data["landmarks"].astype(np.float32)
                present = data["hand_present"].astype(np.float32)
                metadata = json.loads(str(data["metadata_json"].item()))

            label = metadata["label"]
            participant = metadata.get("participant_id", "")
            session = metadata.get("session_id", "")

            if label not in CLASS_TO_INDEX:
                invalid.append(f"{path}: unknown label {label}")
                continue

            if participant not in PARTICIPANT_GROUPS:
                invalid.append(
                    f"{path}: participant {participant!r} has no "
                    "person-group mapping"
                )
                continue

            if landmarks.shape != (SEQUENCE_FRAMES, NUM_LANDMARKS, 3):
                invalid.append(f"{path}: invalid landmark shape {landmarks.shape}")
                continue

            if present.shape != (SEQUENCE_FRAMES,):
                invalid.append(f"{path}: invalid hand_present shape {present.shape}")
                continue

            features = np.concatenate(
                [landmarks.reshape(SEQUENCE_FRAMES, -1), present[:, None]],
                axis=1,
            )

            records.append({
                "path": str(path),
                "features": features,
                "label": label,
                "participant": participant,
                "person_group": PARTICIPANT_GROUPS[participant],
                "session": session,
            })

        except Exception as exc:
            invalid.append(f"{path}: {exc}")

    if invalid:
        print("\nInvalid files:")
        for item in invalid:
            print(" -", item)

    return records


def make_participant_split(records, holdout_participant):
    """Hold out every clip belonging to one actual person."""

    if holdout_participant not in PARTICIPANT_GROUPS:
        raise ValueError(
            f"Unknown holdout participant: {holdout_participant}. "
            f"Known participants: {sorted(PARTICIPANT_GROUPS)}"
        )

    holdout_group = PARTICIPANT_GROUPS[holdout_participant]

    train_records = [
        r for r in records if r["person_group"] != holdout_group
    ]
    val_records = [
        r for r in records if r["person_group"] == holdout_group
    ]

    if not train_records or not val_records:
        raise RuntimeError("Participant split produced an empty training or validation set.")

    train_groups = {r["person_group"] for r in train_records}
    val_groups = {r["person_group"] for r in val_records}

    if train_groups & val_groups:
        raise RuntimeError("Participant leakage detected between train and validation.")

    missing_train = set(ALL_CLASSES) - {r["label"] for r in train_records}
    missing_val = set(ALL_CLASSES) - {r["label"] for r in val_records}

    if missing_train:
        raise RuntimeError(f"Training set is missing classes: {sorted(missing_train)}")
    if missing_val:
        raise RuntimeError(f"Validation set is missing classes: {sorted(missing_val)}")

    return train_records, val_records


class GestureDataset(Dataset):
    def __init__(self, records):
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        x = torch.tensor(record["features"], dtype=torch.float32)
        y = torch.tensor(CLASS_TO_INDEX[record["label"]], dtype=torch.long)
        return x.transpose(0, 1), y


class GestureCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv1d(64, 96, kernel_size=5, padding=2),
            nn.BatchNorm1d(96),
            nn.ReLU(),
            nn.MaxPool1d(2),

            nn.Conv1d(96, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),

            nn.Conv1d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),

            nn.AdaptiveAvgPool1d(1),
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.35),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def evaluate(model, loader, device):
    model.eval()
    actual, predicted = [], []

    with torch.no_grad():
        for x, y in loader:
            logits = model(x.to(device))
            predictions = logits.argmax(dim=1).cpu().numpy()
            actual.extend(y.numpy().tolist())
            predicted.extend(predictions.tolist())

    return actual, predicted


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data",
        default="data/gesture_dataset",
        help="Root directory containing participant folders",
    )
    parser.add_argument(
        "--holdout-participant",
        default="P03",
        help="Participant to reserve entirely for validation",
    )
    parser.add_argument(
        "--output",
        default="models/gesture_cnn_person_holdout_P03",
        help="Separate output directory for this experiment",
    )
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    args = parser.parse_args()

    set_seed(SEED)

    root = Path(args.data)
    output = Path(args.output)

    if not root.exists():
        raise FileNotFoundError(f"Dataset directory not found: {root}")

    records = load_records(root)
    if not records:
        raise RuntimeError("No valid dataset clips found.")

    print(f"\nLoaded {len(records)} valid clips.")
    print("All labels:", dict(Counter(r["label"] for r in records)))
    print("Participant IDs:", sorted({r["participant"] for r in records}))
    print("Actual person groups:", sorted({r["person_group"] for r in records}))

    train_records, val_records = make_participant_split(
        records,
        args.holdout_participant,
    )

    train_counts = Counter(r["label"] for r in train_records)
    val_counts = Counter(r["label"] for r in val_records)

    print("\n===== PARTICIPANT-HELD-OUT SPLIT =====")
    print("Training participant IDs:", sorted({r["participant"] for r in train_records}))
    print("Validation participant IDs:", sorted({r["participant"] for r in val_records}))
    print("Training person groups:", sorted({r["person_group"] for r in train_records}))
    print("Validation person groups:", sorted({r["person_group"] for r in val_records}))
    print("Training clips:", len(train_records), dict(train_counts))
    print("Validation clips:", len(val_records), dict(val_counts))

    train_sessions = {
        (r["participant"], r["session"]) for r in train_records
    }
    val_sessions = {
        (r["participant"], r["session"]) for r in val_records
    }

    print("\nTraining sessions:", sorted(train_sessions))
    print("Validation sessions:", sorted(val_sessions))

    # Every clip from a participant stays in one split.
    # This also keeps adjacent windows from continuous none recordings together.
    train_loader = DataLoader(
        GestureDataset(train_records),
        batch_size=args.batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        GestureDataset(val_records),
        batch_size=args.batch_size,
        shuffle=False,
    )

    device = torch.device("cpu")
    model = GestureCNN(len(ALL_CLASSES)).to(device)

    counts = torch.tensor(
        [train_counts.get(label, 0) for label in ALL_CLASSES],
        dtype=torch.float32,
    )
    if torch.any(counts == 0):
        raise RuntimeError("At least one class is missing from training data.")

    class_weights = counts.sum() / (len(ALL_CLASSES) * counts)
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=1e-4,
    )

    best_val_loss = float("inf")
    best_epoch = 0
    patience = 10
    epochs_without_improvement = 0
    best_state = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)

            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * x.size(0)

        train_loss = total_loss / len(train_records)

        model.eval()
        val_loss_total = 0.0

        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                val_loss_total += criterion(model(x), y).item() * x.size(0)

        val_loss = val_loss_total / len(val_records)
        actual, predicted = evaluate(model, val_loader, device)

        val_accuracy = accuracy_score(actual, predicted)
        val_macro_f1 = f1_score(
            actual,
            predicted,
            labels=list(range(len(ALL_CLASSES))),
            average="macro",
            zero_division=0,
        )

        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | "
            f"val_accuracy={val_accuracy:.3f} | "
            f"val_macro_f1={val_macro_f1:.3f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= patience:
            print(f"\nEarly stopping at epoch {epoch}.")
            break

    if best_state is None:
        raise RuntimeError("Training did not produce a valid model.")

    model.load_state_dict(best_state)
    actual, predicted = evaluate(model, val_loader, device)

    report = classification_report(
        actual,
        predicted,
        labels=list(range(len(ALL_CLASSES))),
        target_names=ALL_CLASSES,
        output_dict=True,
        zero_division=0,
    )

    metrics = {
        "experiment": "participant_held_out_hand_gesture_cnn",
        "holdout_participant": args.holdout_participant,
        "holdout_person_group": PARTICIPANT_GROUPS[args.holdout_participant],
        "participant_group_mapping": PARTICIPANT_GROUPS,
        "seed": SEED,
        "best_epoch": best_epoch,
        "best_validation_loss": best_val_loss,
        "validation_accuracy": accuracy_score(actual, predicted),
        "validation_macro_f1": f1_score(
            actual,
            predicted,
            labels=list(range(len(ALL_CLASSES))),
            average="macro",
            zero_division=0,
        ),
        "class_order": ALL_CLASSES,
        "train_participants": sorted({r["participant"] for r in train_records}),
        "validation_participants": sorted({r["participant"] for r in val_records}),
        "train_counts": dict(train_counts),
        "validation_counts": dict(val_counts),
        "classification_report": report,
        "limitations": [
            "Only two actual people are currently represented in the dataset.",
            "P01 and P02 are the same person and are grouped together.",
            "This is one held-out-person experiment, not a multi-participant study.",
            "Results must not be presented as robust participant generalization.",
            "Continuous non-command windows remain together through participant grouping.",
            "Hand landmarks only; no audio, face or gaze input.",
            "This CNN is an exploratory gesture classifier, not the complete multimodal intent-resolution system.",
        ],
    }

    output.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "model_state_dict": best_state,
            "class_to_index": CLASS_TO_INDEX,
            "index_to_class": INDEX_TO_CLASS,
            "input_channels": 64,
            "sequence_frames": SEQUENCE_FRAMES,
            "num_landmarks": NUM_LANDMARKS,
            "architecture": "GestureCNN",
        },
        output / "gesture_cnn_person_holdout.pt",
    )

    with open(output / "metrics.json", "w") as file:
        json.dump(metrics, file, indent=2)

    print("\n===== FINAL PARTICIPANT-HELD-OUT VALIDATION =====")
    print(classification_report(
        actual,
        predicted,
        labels=list(range(len(ALL_CLASSES))),
        target_names=ALL_CLASSES,
        zero_division=0,
    ))
    print(f"Best epoch: {best_epoch}")
    print(f"Model: {output / 'gesture_cnn_person_holdout.pt'}")
    print(f"Metrics: {output / 'metrics.json'}")
    print("\nInterpret this as a preliminary held-out-person result.")


if __name__ == "__main__":
    main()
