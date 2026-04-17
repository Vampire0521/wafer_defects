# ═══════════════════════════════════════════════════════════════════
#  STEP 9 — Ensemble CNN Training (Colab / Lightning Studio + T4)
# ═══════════════════════════════════════════════════════════════════
#  Trains 3 pretrained CNN models on the wafer defect dataset:
#    1. ResNet-18   (~11M params)
#    2. ResNet-34   (~21M params)
#    3. EfficientNet-B0 (~5M params)
#
#  Upload these files before running:
#    1. wafer_split.npz      (227 MB)
#    2. class_weights.json    (tiny)
#    3. label_map.json        (tiny)
#    4. best_model.pth        (original WaferCNN — kept as backup)
#
#  After training, download these files:
#    - ensemble_resnet18.pth
#    - ensemble_resnet34.pth
#    - ensemble_efficientnet.pth
#    - ensemble_history.json
#    - ensemble_training_curves.png
# ═══════════════════════════════════════════════════════════════════

import numpy as np
import json
import os
import time
import copy
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import torchvision.models as models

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
EPOCHS      = 40          # more epochs for pretrained models
LR          = 1e-4        # lower LR for fine-tuning pretrained weights
PATIENCE    = 7           # more patience since pretrained models converge slower

# ── 3. Load data ────────────────────────────────────────────────────
print("\nLoading data …")
data = np.load("wafer_split.npz")
X_train, y_train = data["X_train"], data["y_train"]
X_test, y_test   = data["X_test"], data["y_test"]

# PyTorch: channel first → (N, 1, H, W)
X_train = np.transpose(X_train, (0, 3, 1, 2))
X_test  = np.transpose(X_test,  (0, 3, 1, 2))

# ── IMPORTANT: Pretrained models expect 3-channel RGB input ────────
# Repeat grayscale channel 3 times: (N, 1, H, W) → (N, 3, H, W)
X_train_3ch = np.repeat(X_train, 3, axis=1)
X_test_3ch  = np.repeat(X_test, 3, axis=1)

print(f"Train: {X_train_3ch.shape}  |  Test: {X_test_3ch.shape}")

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
train_ds = TensorDataset(torch.from_numpy(X_train_3ch).float(),
                          torch.from_numpy(y_train).long())
test_ds  = TensorDataset(torch.from_numpy(X_test_3ch).float(),
                          torch.from_numpy(y_test).long())

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                          num_workers=2, pin_memory=True)
test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False,
                          num_workers=2, pin_memory=True)

print(f"Train batches: {len(train_loader)}  |  Test batches: {len(test_loader)}")

# Free memory
del X_train_3ch, X_test_3ch, X_train, X_test
import gc; gc.collect()


# ═══════════════════════════════════════════════════════════════════
#  5. MODEL DEFINITIONS
# ═══════════════════════════════════════════════════════════════════

def build_resnet18(num_classes=NUM_CLASSES):
    """ResNet-18 pretrained on ImageNet, adapted for 8-class wafer maps."""
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


def build_resnet34(num_classes=NUM_CLASSES):
    """ResNet-34 pretrained on ImageNet, adapted for 8-class wafer maps."""
    model = models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


def build_efficientnet(num_classes=NUM_CLASSES):
    """EfficientNet-B0 pretrained on ImageNet, adapted for 8-class wafer maps."""
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model


# ═══════════════════════════════════════════════════════════════════
#  6. TRAINING FUNCTION
# ═══════════════════════════════════════════════════════════════════

def train_model(model, model_name, save_path, epochs=EPOCHS, lr=LR, patience=PATIENCE):
    """Train a single model with early stopping and LR scheduling."""
    model = model.to(device)
    param_count = sum(p.numel() for p in model.parameters())
    trainable   = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print(f"\n{'═'*70}")
    print(f"  Training: {model_name}")
    print(f"  Parameters: {param_count:,} total  |  {trainable:,} trainable")
    print(f"  Saving to: {save_path}")
    print(f"{'═'*70}")

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_loss = float("inf")
    best_val_acc  = 0.0
    patience_counter = 0
    best_state = None

    print(f"\n{'Epoch':>5}  {'Train Loss':>10}  {'Train Acc':>9}  {'Val Loss':>9}  {'Val Acc':>8}  {'LR':>10}  {'Time':>6}")
    print("-" * 70)

    for epoch in range(1, epochs + 1):
        t0 = time.time()

        # ── Train ─────────────────────────────────────────────
        model.train()
        running_loss, correct, total = 0.0, 0, 0

        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            running_loss += loss.item() * X_batch.size(0)
            _, preds = outputs.max(1)
            correct += (preds == y_batch).sum().item()
            total += X_batch.size(0)

        train_loss = running_loss / total
        train_acc = correct / total

        # ── Validate ──────────────────────────────────────────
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
        current_lr = optimizer.param_groups[0]["lr"]

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        marker = ""
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_acc = val_acc
            patience_counter = 0
            best_state = copy.deepcopy(model.state_dict())
            marker = " ★"
        else:
            patience_counter += 1

        print(f"{epoch:5d}  {train_loss:10.4f}  {train_acc:8.1%}  {val_loss:9.4f}  "
              f"{val_acc:7.1%}  {current_lr:10.2e}  {elapsed:5.1f}s{marker}")

        scheduler.step()

        # Early stopping
        if patience_counter >= patience:
            print(f"\n⏹ Early stopping at epoch {epoch} (no improvement for {patience} epochs)")
            break

    # Save best model
    torch.save(best_state, save_path)
    print(f"\n✓ Best val acc: {best_val_acc:.2%}  |  Saved: {save_path}")

    return history, best_val_acc


# ═══════════════════════════════════════════════════════════════════
#  7. TRAIN ALL 3 MODELS
# ═══════════════════════════════════════════════════════════════════
all_histories = {}
results = {}

print("\n" + "▓" * 70)
print("  ENSEMBLE TRAINING — 3 PRETRAINED MODELS")
print("▓" * 70)

# ── Model 1: ResNet-18 ──────────────────────────────────────────────
model1 = build_resnet18()
hist1, acc1 = train_model(model1, "ResNet-18", "ensemble_resnet18.pth")
all_histories["resnet18"] = hist1
results["ResNet-18"] = acc1
del model1
torch.cuda.empty_cache() if torch.cuda.is_available() else None

# ── Model 2: ResNet-34 ──────────────────────────────────────────────
model2 = build_resnet34()
hist2, acc2 = train_model(model2, "ResNet-34", "ensemble_resnet34.pth")
all_histories["resnet34"] = hist2
results["ResNet-34"] = acc2
del model2
torch.cuda.empty_cache() if torch.cuda.is_available() else None

# ── Model 3: EfficientNet-B0 ────────────────────────────────────────
model3 = build_efficientnet()
hist3, acc3 = train_model(model3, "EfficientNet-B0", "ensemble_efficientnet.pth")
all_histories["efficientnet"] = hist3
results["EfficientNet-B0"] = acc3
del model3
torch.cuda.empty_cache() if torch.cuda.is_available() else None


# ═══════════════════════════════════════════════════════════════════
#  8. ENSEMBLE EVALUATION (Soft Voting)
# ═══════════════════════════════════════════════════════════════════
print("\n" + "▓" * 70)
print("  ENSEMBLE EVALUATION — SOFT VOTING")
print("▓" * 70)

# Reload all 3 models with best weights
models_list = [
    ("ResNet-18",       build_resnet18,    "ensemble_resnet18.pth"),
    ("ResNet-34",       build_resnet34,    "ensemble_resnet34.pth"),
    ("EfficientNet-B0", build_efficientnet,"ensemble_efficientnet.pth"),
]

loaded_models = []
for name, builder, path in models_list:
    m = builder().to(device)
    m.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    m.eval()
    loaded_models.append((name, m))
    print(f"  ✓ Loaded {name} from {path}")

# Run ensemble prediction
ensemble_correct = 0
ensemble_total = 0
individual_correct = {name: 0 for name, _ in loaded_models}

with torch.no_grad():
    for X_batch, y_batch in test_loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)

        # Collect softmax outputs from all models
        all_probs = []
        for name, m in loaded_models:
            output = m(X_batch)
            probs = torch.softmax(output, dim=1)
            all_probs.append(probs)

            # Track individual model accuracy
            _, preds = output.max(1)
            individual_correct[name] += (preds == y_batch).sum().item()

        # Soft voting: average the probabilities
        avg_probs = torch.stack(all_probs).mean(dim=0)
        _, ensemble_preds = avg_probs.max(1)
        ensemble_correct += (ensemble_preds == y_batch).sum().item()
        ensemble_total += y_batch.size(0)

ensemble_acc = ensemble_correct / ensemble_total

print(f"\n{'='*55}")
print(f"  INDIVIDUAL MODEL ACCURACIES")
print(f"{'='*55}")
for name, _ in loaded_models:
    acc = individual_correct[name] / ensemble_total
    print(f"  {name:<20s}: {acc:7.2%}  ({individual_correct[name]}/{ensemble_total})")

print(f"\n{'═'*55}")
print(f"  ★ ENSEMBLE ACCURACY (Soft Voting)")
print(f"{'═'*55}")
print(f"  Ensemble:            {ensemble_acc:7.2%}  ({ensemble_correct}/{ensemble_total})")
print(f"  Original WaferCNN:    91.70%  (reference)")
improvement = (ensemble_acc - 0.917) * 100
print(f"  Improvement:         +{improvement:.1f} percentage points")


# ═══════════════════════════════════════════════════════════════════
#  9. SAVE TRAINING HISTORY
# ═══════════════════════════════════════════════════════════════════
ensemble_data = {
    "histories": all_histories,
    "individual_accuracies": {name: individual_correct[name] / ensemble_total
                              for name, _ in loaded_models},
    "ensemble_accuracy": ensemble_acc,
    "original_accuracy": 0.917,
}

with open("ensemble_history.json", "w") as f:
    json.dump(ensemble_data, f, indent=2)
print(f"\nSaved: ensemble_history.json")


# ═══════════════════════════════════════════════════════════════════
#  10. PLOT TRAINING CURVES FOR ALL 3 MODELS
# ═══════════════════════════════════════════════════════════════════
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

fig, axes = plt.subplots(2, 3, figsize=(18, 10))

colors = {"resnet18": "#e74c3c", "resnet34": "#3498db", "efficientnet": "#2ecc71"}
titles = {"resnet18": "ResNet-18", "resnet34": "ResNet-34", "efficientnet": "EfficientNet-B0"}

for col, (key, hist) in enumerate(all_histories.items()):
    epochs_range = range(1, len(hist["train_loss"]) + 1)

    # Loss
    axes[0, col].plot(epochs_range, hist["train_loss"], "-", label="Train",
                      color=colors[key], alpha=0.7)
    axes[0, col].plot(epochs_range, hist["val_loss"], "--", label="Val",
                      color=colors[key])
    axes[0, col].set_title(f"{titles[key]} — Loss", fontweight="bold")
    axes[0, col].set_xlabel("Epoch")
    axes[0, col].set_ylabel("Loss")
    axes[0, col].legend()
    axes[0, col].grid(True, alpha=0.3)

    # Accuracy
    axes[1, col].plot(epochs_range, hist["train_acc"], "-", label="Train",
                      color=colors[key], alpha=0.7)
    axes[1, col].plot(epochs_range, hist["val_acc"], "--", label="Val",
                      color=colors[key])
    axes[1, col].set_title(f"{titles[key]} — Accuracy", fontweight="bold")
    axes[1, col].set_xlabel("Epoch")
    axes[1, col].set_ylabel("Accuracy")
    axes[1, col].legend()
    axes[1, col].grid(True, alpha=0.3)
    axes[1, col].set_ylim(0.5, 1.02)

fig.suptitle(f"Ensemble Training Curves  |  Ensemble Accuracy: {ensemble_acc:.2%}",
             fontsize=16, fontweight="bold")
plt.tight_layout()
plt.savefig("ensemble_training_curves.png", dpi=150, bbox_inches="tight")
print("Saved: ensemble_training_curves.png")

# ── Accuracy comparison bar chart ───────────────────────────────────
fig2, ax = plt.subplots(figsize=(10, 5))
names = ["Original\nWaferCNN"]
accs  = [0.917]
bar_colors = ["#95a5a6"]

for name, _ in loaded_models:
    names.append(name)
    accs.append(individual_correct[name] / ensemble_total)
    bar_colors.append(colors.get(name.lower().replace("-", "").replace(" ", ""),
                                  list(colors.values())[len(accs) % 3]))

names.append("★ Ensemble\n(Soft Voting)")
accs.append(ensemble_acc)
bar_colors.append("#f39c12")

# Fix bar colors for individual models
bar_colors = ["#95a5a6", "#e74c3c", "#3498db", "#2ecc71", "#f39c12"]

bars = ax.bar(names, accs, color=bar_colors, edgecolor="white", linewidth=1.5)

for bar, acc in zip(bars, accs):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003,
            f"{acc:.2%}", ha="center", fontweight="bold", fontsize=11)

ax.set_ylim(0.85, 1.02)
ax.set_ylabel("Accuracy", fontsize=12)
ax.set_title("Model Accuracy Comparison — Original vs Ensemble", fontsize=14, fontweight="bold")
ax.axhline(y=0.917, color="#95a5a6", linestyle="--", alpha=0.5, label="Original WaferCNN baseline")
ax.legend()
ax.grid(axis="y", alpha=0.3)
ax.spines[["top", "right"]].set_visible(False)

plt.tight_layout()
plt.savefig("ensemble_comparison.png", dpi=150, bbox_inches="tight")
print("Saved: ensemble_comparison.png")


# ═══════════════════════════════════════════════════════════════════
#  11. FINAL SUMMARY
# ═══════════════════════════════════════════════════════════════════
print(f"\n{'═'*60}")
print("STEP 9 COMPLETE — Ensemble Training Finished!")
print(f"{'═'*60}")
print(f"\n  Individual Models:")
for name, _ in loaded_models:
    acc = individual_correct[name] / ensemble_total
    print(f"    {name:<20s}: {acc:.2%}")
print(f"\n  ★ Ensemble (Soft Voting) : {ensemble_acc:.2%}")
print(f"    Original WaferCNN      : 91.70%")
print(f"    Improvement            : +{improvement:.1f}pp")
print(f"\n  Files to download:")
print(f"    ensemble_resnet18.pth         — ResNet-18 weights")
print(f"    ensemble_resnet34.pth         — ResNet-34 weights")
print(f"    ensemble_efficientnet.pth     — EfficientNet-B0 weights")
print(f"    ensemble_history.json         — training history + accuracies")
print(f"    ensemble_training_curves.png  — training curves (all 3)")
print(f"    ensemble_comparison.png       — accuracy comparison chart")
print(f"\n⬇️  Download all 6 files back to your laptop!")
