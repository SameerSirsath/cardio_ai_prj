"""
GPU-Accelerated 1D CNN Training Script (NVIDIA CUDA)
Course: Advanced Neural Network Architectures (2307411T)

Optimized for: NVIDIA GeForce RTX 3050 Laptop GPU (and any CUDA GPU)
Requires: torch (with CUDA support)

Install CUDA PyTorch:
    pip install torch --index-url https://download.pytorch.org/whl/cu121

Usage:
    python train_gpu.py --epochs 20 --batch-size 64 --lr 0.001
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np


def check_gpu():
    # Ensure site-packages containing CUDA PyTorch is always accessible
    custom_paths = [
        r"C:\Users\samee\AppData\Local\Programs\Python\Python311\Lib\site-packages",
        r"C:\Users\samee\AppData\Roaming\Python\Python311\site-packages",
    ]
    for p in custom_paths:
        if os.path.exists(p) and p not in sys.path:
            sys.path.insert(0, p)

    try:
        import torch
    except ImportError:
        print("\n❌ PyTorch is not installed in this environment.")
        print("To enable NVIDIA GPU training on Windows, run:")
        print("    pip install torch --index-url https://download.pytorch.org/whl/cu121\n")
        sys.exit(1)

    if not torch.cuda.is_available():
        print("\n⚠️ CUDA is not detected by PyTorch.")
        print("Please ensure you installed the CUDA-enabled PyTorch build:")
        print("    pip install torch --index-url https://download.pytorch.org/whl/cu121\n")
        sys.exit(1)

    device_name = torch.cuda.get_device_name(0)
    total_mem = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    print(f"\n🚀 GPU Accelerated Training Initialized!")
    print(f"   Device: {device_name}")
    print(f"   Dedicated VRAM: {total_mem:.2f} GB")
    print(f"   CUDA Capability: {torch.cuda.get_device_capability(0)}")
    return torch.device("cuda:0")


def load_dataset(data_dir: Path, segment_length: int = 360, max_beats_per_record: int = 1000):
    """Load MIT-BIH Arrhythmia Dataset segments centered on annotated beats."""
    beat_to_class = {
        "N": 0,  # Normal
        "V": 1,  # PVC
        "A": 2,  # Atrial Premature
        "L": 3,  # Left Bundle Branch Block
        "R": 4,  # Right Bundle Branch Block
        "OTHER": 5,
    }
    class_names = ["Normal", "PVC", "Atrial_Premature", "LBBB", "RBBB", "Other"]

    X_list, y_list = [], []
    subfolders = ["mitdb_npy", "incartdb_npy", "svdb_npy"]
    for sub in subfolders:
        sub_path = data_dir / sub
        if not sub_path.exists():
            continue

        print(f"Loading {sub}...")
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
                count = 0
                for beat_idx, beat_type in beats:
                    if count >= max_beats_per_record:
                        break
                    beat_idx = int(beat_idx)
                    beat_type = beat_type.strip()
                    cls_idx = beat_to_class.get(beat_type, 5)

                    start = max(0, beat_idx - segment_length // 2)
                    end = start + segment_length
                    if end <= len(signal):
                        seg = signal[start:end]
                        mean = np.mean(seg)
                        std = np.std(seg)
                        if std > 1e-6:
                            seg = (seg - mean) / std
                        X_list.append(seg)
                        y_list.append(cls_idx)
                        count += 1
            except Exception:
                continue

    X = np.array(X_list, dtype=np.float32)[:, np.newaxis, :]  # Shape: (B, 1, 360) for PyTorch Conv1d
    y = np.array(y_list, dtype=np.int64)
    print(f"Total Beats Loaded: {len(X)} across 6 classes.\n")
    return X, y, class_names


def main():
    parser = argparse.ArgumentParser(description="GPU Training on NVIDIA RTX 3050")
    parser.add_argument("--data-dir", type=str, default="data/db_npy", help="Path to db_npy root")
    parser.add_argument("--epochs", type=int, default=15, help="Number of epochs")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate")
    args = parser.parse_args()

    # Verify CUDA device
    device = check_gpu()
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    from sklearn.model_selection import train_test_split

    # Load data
    data_dir = Path(args.data_dir)
    X, y, class_names = load_dataset(data_dir)

    # Train / Val / Test split
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.30, random_state=42, stratify=y)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp)

    train_loader = DataLoader(TensorDataset(torch.tensor(X_train), torch.tensor(y_train)), batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(torch.tensor(X_val), torch.tensor(y_val)), batch_size=args.batch_size, shuffle=False)

    # Define PyTorch 1D CNN Architecture matching the course specification
    class Conv1DNet(nn.Module):
        def __init__(self, num_classes=6):
            super().__init__()
            # Block 1
            self.block1 = nn.Sequential(
                nn.Conv1d(1, 64, kernel_size=5, padding=2),
                nn.BatchNorm1d(64),
                nn.ReLU(),
                nn.MaxPool1d(2),
                nn.Dropout(0.2),
            )
            # Block 2
            self.block2 = nn.Sequential(
                nn.Conv1d(64, 128, kernel_size=5, padding=2),
                nn.BatchNorm1d(128),
                nn.ReLU(),
                nn.MaxPool1d(2),
                nn.Dropout(0.2),
            )
            # Block 3
            self.block3 = nn.Sequential(
                nn.Conv1d(128, 256, kernel_size=3, padding=1),
                nn.BatchNorm1d(256),
                nn.ReLU(),
                nn.AdaptiveAvgPool1d(1),
                nn.Dropout(0.3),
            )
            # Classification Head
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Linear(256, 256),
                nn.ReLU(),
                nn.Dropout(0.4),
                nn.Linear(256, num_classes),
            )

        def forward(self, x):
            x = self.block1(x)
            x = self.block2(x)
            x = self.block3(x)
            x = self.classifier(x)
            return x

    model = Conv1DNet(num_classes=len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2, verbose=True)

    print(f"Model successfully allocated to GPU VRAM ({torch.cuda.memory_allocated(0)/(1024**2):.1f} MB used).")
    print("-" * 65)

    best_val_acc = 0.0
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        # Training Phase
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * batch_x.size(0)
            preds = outputs.argmax(dim=1)
            train_correct += (preds == batch_y).sum().item()
            train_total += batch_y.size(0)

        # Validation Phase
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                outputs = model(batch_x)
                loss = criterion(outputs, batch_y)
                val_loss += loss.item() * batch_x.size(0)
                preds = outputs.argmax(dim=1)
                val_correct += (preds == batch_y).sum().item()
                val_total += batch_y.size(0)

        train_loss /= train_total
        train_acc = (train_correct / train_total) * 100
        val_loss /= val_total
        val_acc = (val_correct / val_total) * 100

        scheduler.step(val_loss)

        print(f"Epoch [{epoch:02d}/{args.epochs:02d}] "
              f"| Train Loss: {train_loss:.4f} Acc: {train_acc:.2f}% "
              f"| Val Loss: {val_loss:.4f} Acc: {val_acc:.2f}% "
              f"| GPU VRAM: {torch.cuda.memory_allocated(0)/(1024**2):.1f}MB")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), "models/best_1d_cnn_gpu.pth")

    total_time = time.time() - start_time
    print("-" * 65)
    print(f"✅ GPU Training Complete in {total_time:.2f} seconds ({total_time/args.epochs:.2f} s/epoch)!")
    print(f"🏆 Best Validation Accuracy on GPU: {best_val_acc:.2f}%")
    print(f"💾 GPU Weights Saved: models/best_1d_cnn_gpu.pth")


if __name__ == "__main__":
    main()
