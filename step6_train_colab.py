# ═══════════════════════════════════════════════════════════════════
#  STEP 6 — Wafer CNN Training (Google Colab + T4 GPU)
# ═══════════════════════════════════════════════════════════════════
# Upload these files to Colab before running:
#   1. wafer_split.npz      (227 MB)
#   2. class_weights.json    (tiny)
#   3. label_map.json        (tiny)
# ═══════════════════════════════════════════════════════════════════

import numpy as np
import json
import os
import time
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# ── 1. Device setup ─────────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"PyTorch  : {torch.__version__}")
print(f"Device   : {device}")
if torch.cuda.is_available():
    print(f"GPU      : {torch.cuda.get_device_name(0)}")
    print(f"GPU RAM  : {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

# ── 2. Config ───────────────────────────────────────────────────────
IMG_SIZE    = 64
NUM_CLASSES = 8
BATCH_SIZE  = 64
EPOCHS      = 30
LR          = 1e-3
PATIENCE    = 5   # early stopping patience

# ── 3. Load data ────────────────────────────────────────────────────
print("\nLoading data …")
data = np.load("wafer_split.npz")
X_train, y_train = data["X_train"], data["y_train"]
X_test, y_test   = data["X_test"], data["y_test"]

# PyTorch: channel first → (N, 1, H, W)
X_train = np.transpose(X_train, (0, 3, 1, 2))
X_test  = np.transpose(X_test,  (0, 3, 1, 2))

print(f"Train: {X_train.shape}  |  Test: {X_test.shape}")

# Load class weights
with open("class_weights.json") as f:
    cw = json.load(f)
class_weights = torch.tensor([cw[str(i)] for i in range(NUM_CLASSES)],
                              dtype=torch.float32).to(device)
print(f"Class weights: {class_weights.cpu().numpy()}")

# Load label map
with open("label_map.json") as f:
    lm = json.load(f)
idx_to_label = {int(k): v for k, v in lm["idx_to_label"].items()}

# ── 4. Create DataLoaders ───────────────────────────────────────────
train_ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train).long())
test_ds  = TensorDataset(torch.from_numpy(X_test),  torch.from_numpy(y_test).long())

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                          num_workers=2, pin_memory=True)
test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False,
                          num_workers=2, pin_memory=True)

print(f"Train batches: {len(train_loader)}  |  Test batches: {len(test_loader)}")

# ── 5. Model definition (same as step5) ────────────────────────────
class WaferCNN(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32),
            nn.ReLU(), nn.MaxPool2d(2))
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64),
            nn.ReLU(), nn.MaxPool2d(2))
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128),
            nn.ReLU(), nn.MaxPool2d(2))
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(128, 128), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(128, num_classes))

    def forward(self, x):
        return self.classifier(self.block3(self.block2(self.block1(x))))

model = WaferCNN(NUM_CLASSES).to(device)
print(f"\nModel params: {sum(p.numel() for p in model.parameters()):,}")

# ── 6. Loss, optimizer, scheduler ──────────────────────────────────
criterion = nn.CrossEntropyLoss(weight=class_weights)
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="min", factor=0.5, patience=2
)

# ── 7. Training loop with early stopping ───────────────────────────
history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
best_val_loss = float("inf")
patience_counter = 0

print(f"\n{'='*65}")
print(f"{'Epoch':>5}  {'Train Loss':>10}  {'Train Acc':>9}  {'Val Loss':>9}  {'Val Acc':>8}  {'Time':>6}")
print(f"{'='*65}")

for epoch in range(1, EPOCHS + 1):
    t0 = time.time()

    # ── Train ───────────────────────────────────────────────
    model.train()
    running_loss, correct, total = 0.0, 0, 0

    for X_batch, y_batch in train_loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)

        optimizer.zero_grad()
        outputs = model(X_batch)
        loss = criterion(outputs, y_batch)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * X_batch.size(0)
        _, preds = outputs.max(1)
        correct += (preds == y_batch).sum().item()
        total += X_batch.size(0)

    train_loss = running_loss / total
    train_acc = correct / total

    # ── Validate ────────────────────────────────────────────
    model.eval()
    val_loss, val_correct, val_total = 0.0, 0, 0

    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)

            val_loss += loss.item() * X_batch.size(0)
            _, preds = outputs.max(1)
            val_correct += (preds == y_batch).sum().item()
            val_total += X_batch.size(0)

    val_loss /= val_total
    val_acc = val_correct / val_total

    elapsed = time.time() - t0
    history["train_loss"].append(train_loss)
    history["train_acc"].append(train_acc)
    history["val_loss"].append(val_loss)
    history["val_acc"].append(val_acc)

    marker = ""
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        patience_counter = 0
        torch.save(model.state_dict(), "best_model.pth")
        marker = " ★ best"
    else:
        patience_counter += 1

    print(f"{epoch:5d}  {train_loss:10.4f}  {train_acc:8.1%}  {val_loss:9.4f}  {val_acc:7.1%}  {elapsed:5.1f}s{marker}")

    scheduler.step(val_loss)

    # Early stopping
    if patience_counter >= PATIENCE:
        print(f"\n⏹ Early stopping at epoch {epoch} (no improvement for {PATIENCE} epochs)")
        break

# ── 8. Save training history ───────────────────────────────────────
with open("training_history.json", "w") as f:
    json.dump(history, f, indent=2)

# ── 9. Plot training curves ────────────────────────────────────────
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

epochs_range = range(1, len(history["train_loss"]) + 1)

# Loss
ax1.plot(epochs_range, history["train_loss"], "o-", label="Train Loss", color="#e74c3c")
ax1.plot(epochs_range, history["val_loss"], "o-", label="Val Loss", color="#3498db")
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Loss")
ax1.set_title("Training & Validation Loss", fontweight="bold")
ax1.legend()
ax1.grid(True, alpha=0.3)

# Accuracy
ax2.plot(epochs_range, history["train_acc"], "o-", label="Train Acc", color="#e74c3c")
ax2.plot(epochs_range, history["val_acc"], "o-", label="Val Acc", color="#3498db")
ax2.set_xlabel("Epoch")
ax2.set_ylabel("Accuracy")
ax2.set_title("Training & Validation Accuracy", fontweight="bold")
ax2.legend()
ax2.grid(True, alpha=0.3)
ax2.set_ylim(0, 1.05)

fig.suptitle("WaferCNN Training Curves", fontsize=15, fontweight="bold")
plt.tight_layout()
plt.savefig("training_curves.png", dpi=150, bbox_inches="tight")
print("\nSaved: training_curves.png")

# ── 10. Final summary ──────────────────────────────────────────────
best_epoch = np.argmin(history["val_loss"]) + 1
print(f"\n{'='*60}")
print("STEP 6 COMPLETE — Training finished!")
print(f"{'='*60}")
print(f"  Best epoch     : {best_epoch}")
print(f"  Best val loss  : {min(history['val_loss']):.4f}")
print(f"  Best val acc   : {history['val_acc'][best_epoch-1]:.1%}")
print(f"  Total epochs   : {len(history['train_loss'])}")
print(f"\nFiles saved:")
print(f"  best_model.pth       — trained model weights")
print(f"  training_history.json — loss/acc per epoch")
print(f"  training_curves.png  — loss & accuracy plots")
print(f"\n⬇️  Download these 3 files back to your laptop!")
