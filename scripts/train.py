"""
Training script for the eye-state and yawn classifiers.

Usage
-----
# Train eye classifier (open vs closed)
python scripts/train.py --task eye --epochs 20

# Train yawn classifier
python scripts/train.py --task yawn --epochs 20

# Fine-tune from a checkpoint
python scripts/train.py --task eye --epochs 10 --resume models/eye_classifier.pth

Checkpoints are saved to models/ after each epoch if val loss improves.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

import config
from src.data.dataset import FatigueCropDataset
from src.models.mobilenet import BinaryMobileNetV2

TASK_CFG = {
    "eye":  {
        "data_root": os.path.join(config.PROCESSED_DATA_DIR, "eye"),
        "out_path":  config.EYE_MODEL_PATH,
    },
    "yawn": {
        "data_root": os.path.join(config.PROCESSED_DATA_DIR, "yawn"),
        "out_path":  config.YAWN_MODEL_PATH,
    },
}


def train(task: str, epochs: int, batch_size: int, lr: float, resume: str | None) -> None:
    cfg = TASK_CFG[task]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Train] Task={task}  Device={device}  Epochs={epochs}")

    # ── Dataset split ────────────────────────────────────────────────────────
    # Build train and val datasets separately so each gets the right transform,
    # then assign them the same deterministic index split.
    train_full = FatigueCropDataset(cfg["data_root"], train=True)
    val_full   = FatigueCropDataset(cfg["data_root"], train=False)
    n_total = len(train_full)

    # 15 % validation; minimum 2 samples
    n_val   = max(2, int(0.15 * n_total))
    n_train = n_total - n_val

    rng = torch.Generator().manual_seed(42)
    all_indices = torch.randperm(n_total, generator=rng).tolist()
    train_indices = all_indices[:n_train]
    val_indices   = all_indices[n_train:]

    train_ds = Subset(train_full, train_indices)
    val_ds   = Subset(val_full,   val_indices)

    # Class distribution in training split (used for weighted loss)
    train_labels = [train_full._samples[i][1] for i in train_indices]
    n_pos = sum(train_labels)
    n_neg = n_train - n_pos

    # num_workers=0 avoids file-locking issues on Windows (e.g. OneDrive sync)
    nw = 0
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=nw, pin_memory=False)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                              num_workers=nw, pin_memory=False)
    print(f"[Train] Samples — train: {n_train} (pos={n_pos}, neg={n_neg}), val: {n_val}  (workers={nw})")

    # Model
    model = BinaryMobileNetV2(pretrained=(resume is None)).to(device)
    if resume and os.path.exists(resume):
        model.load_state_dict(torch.load(resume, map_location=device))
        print(f"[Train] Resumed from {resume}")

    # Freeze backbone for first 5 epochs so only the head trains initially
    for param in model.backbone.features.parameters():
        param.requires_grad = False

    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()), lr=lr
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=4, factor=0.5
    )
    # Weighted BCE to handle class imbalance (important for small yawn dataset)
    pos_weight = torch.tensor([n_neg / max(n_pos, 1)], dtype=torch.float32).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    os.makedirs(os.path.dirname(cfg["out_path"]), exist_ok=True)

    best_val_loss = float("inf")
    early_stop_patience = 12
    epochs_no_improve = 0
    history: list[dict] = []

    for epoch in range(1, epochs + 1):
        # Unfreeze backbone after 5 epochs for full fine-tuning
        if epoch == 6:
            for param in model.backbone.features.parameters():
                param.requires_grad = True
            optimizer = torch.optim.Adam(model.parameters(), lr=lr * 0.1)

        # ── Training ────────────────────────────────────────────────────────
        model.train()
        train_loss = 0.0
        for imgs, labels in train_loader:
            imgs   = imgs.to(device)
            labels = labels.float().unsqueeze(1).to(device)
            optimizer.zero_grad()
            loss = criterion(model(imgs), labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * imgs.size(0)
        train_loss /= n_train

        # ── Validation ──────────────────────────────────────────────────────
        model.eval()
        val_loss  = 0.0
        correct   = 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs   = imgs.to(device)
                labels = labels.float().unsqueeze(1).to(device)
                logits = model(imgs)
                val_loss += criterion(logits, labels).item() * imgs.size(0)
                preds = (torch.sigmoid(logits) >= 0.5).float()
                correct += (preds == labels).sum().item()
        val_loss /= len(val_ds)
        val_acc   = correct / len(val_ds)

        scheduler.step(val_loss)
        print(f"Epoch {epoch:3d}/{epochs} | "
              f"train_loss={train_loss:.4f}  val_loss={val_loss:.4f}  "
              f"val_acc={val_acc:.3f}")

        history.append({"epoch": epoch, "train_loss": train_loss,
                         "val_loss": val_loss, "val_acc": val_acc})

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_no_improve = 0
            torch.save(model.state_dict(), cfg["out_path"])
            print(f"           ✓ Saved best model → {cfg['out_path']}")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= early_stop_patience:
                print(f"[Train] Early stopping — no improvement for {early_stop_patience} epochs.")
                break

    log_path = cfg["out_path"].replace(".pth", "_history.json")
    with open(log_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"[Train] Saved training history → {log_path}")
    print(f"\n[Train] Finished. Best val loss: {best_val_loss:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task",       required=True, choices=["eye", "yawn"])
    parser.add_argument("--epochs",     type=int,   default=50,
                        help="Max epochs (default 50; early stopping kicks in earlier)")
    parser.add_argument("--batch-size", type=int,   default=16,
                        help="Batch size — keep at 8-16 for small datasets (default 16)")
    parser.add_argument("--lr",         type=float, default=1e-3)
    parser.add_argument("--resume",     type=str,   default=None,
                        help="Path to checkpoint to resume from")
    args = parser.parse_args()
    train(args.task, args.epochs, args.batch_size, args.lr, args.resume)
