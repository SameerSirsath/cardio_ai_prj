"""
Model Training Script for 1D CNN Arrhythmia Detection
Course: Advanced Neural Network Architectures (2307411T)

Optimized for high accuracy on MIT-BIH Arrhythmia Dataset.
Trains in native Keras (.keras) format with GPU acceleration.

Usage:
    python train.py --epochs 20 --batch-size 64 --lr 0.001
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

# Enable PyTorch backend for Keras 3 if CUDA GPU is available
custom_paths = [
    r"C:\Users\samee\AppData\Local\Programs\Python\Python311\Lib\site-packages",
    r"C:\Users\samee\AppData\Roaming\Python\Python311\site-packages",
]
for p in custom_paths:
    if os.path.exists(p) and p not in sys.path:
        sys.path.insert(0, p)

try:
    import torch
    if torch.cuda.is_available():
        os.environ["KERAS_BACKEND"] = "torch"
        print(f"🚀 GPU Acceleration Enabled: {torch.cuda.get_device_name(0)} (Keras backend: torch)")
except Exception:
    pass

import keras
from keras import layers, models
from keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

from src.models import build_1d_cnn


def load_dataset(
    data_dir: Path, 
    segment_length: int = 360, 
    max_normal_beats: int = 8000
) -> Tuple[np.ndarray, np.ndarray, Dict[str, int]]:
    """Load MIT-BIH Arrhythmia Dataset segments centered on annotated beats with class balancing."""
    beat_to_class = {
        "N": 0,  # Normal
        "V": 1,  # PVC (Premature Ventricular Contraction)
        "A": 2,  # Atrial Premature
        "a": 2,  # Aberrated Atrial Premature
        "S": 2,  # Supraventricular Premature (Atrial/Nodal)
        "J": 2,  # Nodal Premature
        "L": 3,  # Left Bundle Branch Block
        "R": 4,  # Right Bundle Branch Block
        "OTHER": 5,
    }
    class_names = ["Normal", "PVC", "Atrial_Premature", "LBBB", "RBBB", "Other"]
    class_to_index = {name: i for i, name in enumerate(class_names)}

    X_list: List[np.ndarray] = []
    y_list: List[int] = []

    normal_count = 0
    subfolders = ["mitdb_npy", "incartdb_npy", "svdb_npy"]
    for sub in subfolders:
        sub_path = data_dir / sub
        if not sub_path.exists():
            continue

        print(f"Scanning records in {sub}...")
        record_ids = set()
        for f in sub_path.glob("*_SIG_II.npy"):
            record_ids.add(f.stem.replace("_SIG_II", ""))

        for rec_id in sorted(record_ids):
            sig_file = sub_path / f"{rec_id}_SIG_II.npy"
            beat_file = sub_path / f"{rec_id}_BEAT.npy"
            if not sig_file.exists() or not beat_file.exists():
                continue

            try:
                signal = np.load(sig_file)
                beats = np.load(beat_file)
                if len(signal) == 0 or len(beats) == 0:
                    continue

                for beat_idx, beat_type in beats:
                    beat_idx = int(beat_idx)
                    beat_type = beat_type.strip()
                    cls_idx = beat_to_class.get(beat_type, beat_to_class["OTHER"])

                    # Cap normal beats to prevent overwhelming minority classes
                    if cls_idx == 0:
                        if normal_count >= max_normal_beats:
                            continue
                        normal_count += 1

                    # Extract centered window (360 samples)
                    start = max(0, beat_idx - segment_length // 2)
                    end = start + segment_length
                    if end > len(signal):
                        start = max(0, len(signal) - segment_length)
                        end = len(signal)

                    segment = signal[start:end]
                    if len(segment) < segment_length:
                        segment = np.pad(segment, (0, segment_length - len(segment)), mode="constant")

                    # Z-score normalize
                    mean = float(np.mean(segment))
                    std = float(np.std(segment))
                    if std > 1e-6:
                        segment = (segment - mean) / std

                    X_list.append(segment)
                    y_list.append(cls_idx)
            except Exception:
                continue

    X = np.array(X_list, dtype=np.float32)[:, :, np.newaxis]
    y = np.array(y_list, dtype=np.int32)
    print(f"Loaded {len(X)} balanced ECG segments across {len(np.unique(y))} classes.")
    for idx, name in enumerate(class_names):
        print(f"   - {name:<18}: {(y == idx).sum()} samples")
    return X, y, class_to_index


def main():
    parser = argparse.ArgumentParser(description="Train 1D CNN for Arrhythmia Classification in Keras format")
    parser.add_argument("--data-dir", type=str, default="data/db_npy", help="Path to db_npy root")
    parser.add_argument("--epochs", type=int, default=20, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    parser.add_argument("--out-model", type=str, default="models/cardioai_1d_cnn.keras", help="Output path (.keras)")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        print(f"Error: Data directory not found at {data_dir}")
        return

    # 1. Load Data
    X, y, class_to_index = load_dataset(data_dir)

    # 2. Train-Validation-Test Split (70% train, 15% val, 15% test)
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.30, random_state=42, stratify=y)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp)
    print(f"\nDataset Split -> Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

    # Calculate balanced class weights
    classes_present = np.unique(y_train)
    weights = compute_class_weight(class_weight="balanced", classes=classes_present, y=y_train)
    class_weight_dict = {int(c): float(w) for c, w in zip(classes_present, weights)}
    print(f"Class Weights Computed: {class_weight_dict}")

    # Ensure output directories exist
    out_path = Path(args.out_model)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Save test set for evaluation
    np.save("models/test_X.npy", X_test[:1000])
    np.save("models/test_y.npy", y_test[:1000])
    print("Saved sample test partition to models/test_X.npy and models/test_y.npy")

    # 3. Save Labels Mapping
    labels_dict = {i: name for name, i in class_to_index.items()}
    labels_path = out_path.with_suffix(".labels.json")
    with open(labels_path, "w", encoding="utf-8") as f:
        json.dump(labels_dict, f, indent=2)
    print(f"Saved labels mapping to {labels_path}")

    # Also save to finetuned_mitdb.labels.json
    with open("models/finetuned_mitdb.labels.json", "w", encoding="utf-8") as f:
        json.dump(labels_dict, f, indent=2)

    # 4. Build Model Architecture
    model = build_1d_cnn(input_shape=(360, 1), num_classes=len(class_to_index))
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=args.lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    # 5. Callbacks
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5, verbose=1),
        ModelCheckpoint(str(out_path), monitor="val_accuracy", save_best_only=True, verbose=1),
    ]

    # 6. Fit Model
    print(f"\nStarting Keras Training Pipeline (Target: {out_path})...")
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        class_weight=class_weight_dict,
        callbacks=callbacks,
        verbose=1,
    )

    # Ensure best model is saved
    model.save(str(out_path))
    # Also save as finetuned_mitdb.keras for seamless interoperability
    model.save("models/finetuned_mitdb.keras")

    # 7. Save Training History
    hist_path = Path("models/training_history.json")
    with open(hist_path, "w", encoding="utf-8") as f:
        json.dump({k: [float(v) for v in vals] for k, vals in history.history.items()}, f, indent=2)

    # 8. Test Set Evaluation
    print("\n--- Final Test Set Evaluation ---")
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"🏆 Test Loss: {test_loss:.4f} | Test Accuracy: {test_acc * 100:.2f}%")
    print(f"💾 Keras Model successfully trained and saved: {out_path}")
    print(f"💾 Interoperability checkpoint saved: models/finetuned_mitdb.keras")


if __name__ == "__main__":
    main()
