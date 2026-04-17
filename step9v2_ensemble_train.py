# ═══════════════════════════════════════════════════════════════════
#  STEP 9v2 — Improved Ensemble Training (Colab / Lightning Studio)
# ═══════════════════════════════════════════════════════════════════
#  Fixes V1 overfitting with:
#    ✓ Layer freezing (fine-tune only last layers)
#    ✓ Strong data augmentation (RandomCrop, Erasing, GaussianBlur)
#    ✓ Mixup augmentation (blends two images during training)
#    ✓ Label smoothing (prevents overconfident predictions)
#    ✓ LR warmup + cosine annealing
#    ✓ Heavier dropout (0.5)
#
#  Upload: wafer_split.npz, class_weights.json, label_map.json
#  Download: ensemble_v2_*.pth, ensemble_v2_history.json,
#            ensemble_v2_training_curves.png, ensemble_v2_comparison.png
# ═══════════════════════════════════════════════════════════════════

import numpy as np
import json
import os
import time
import copy
import gc
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import torchvision.models as models
import torchvision.transforms as T

# ── 1. Device ───────────────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"PyTorch  : {torch.__version__}")
print(f"Device   : {device}")
if torch.cuda.is_available():
    print(f"GPU      : {torch.cuda.get_device_name(0)}")
    print(f"GPU RAM  : {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

# ── 2. Config ───────────────────────────────────────────────────────
IMG_SIZE       = 64
NUM_CLASSES    = 8
BATCH_SIZE     = 64
EPOCHS         = 50
LR             = 5e-4
WARMUP_EPOCHS  = 3
PATIENCE       = 10
LABEL_SMOOTH   = 0.1
MIXUP_ALPHA    = 0.2
FREEZE_RATIO   = 0.6   # freeze first 60% of backbone layers

# ── 3. Load data ────────────────────────────────────────────────────
print("\nLoading data …")
data = np.load("wafer_split.npz")
X_train, y_train = data["X_train"], data["y_train"]
X_test, y_test   = data["X_test"], data["y_test"]

# PyTorch channel-first: (N, 1, H, W)
X_train = np.transpose(X_train, (0, 3, 1, 2))
X_test  = np.transpose(X_test,  (0, 3, 1, 2))

# Repeat grayscale → 3 channels for pretrained models
X_train_3ch = np.repeat(X_train, 3, axis=1).astype(np.float32)
X_test_3ch  = np.repeat(X_test,  3, axis=1).astype(np.float32)

print(f"Train: {X_train_3ch.shape}  |  Test: {X_test_3ch.shape}")

# Class weights
with open("class_weights.json") as f:
    cw = json.load(f)
class_weights = torch.tensor([cw[str(i)] for i in range(NUM_CLASSES)],
                              dtype=torch.float32).to(device)

with open("label_map.json") as f:
    lm = json.load(f)
idx_to_label = {int(k): v for k, v in lm["idx_to_label"].items()}

del X_train, X_test; gc.collect()

# ── 4. DataLoaders ──────────────────────────────────────────────────
train_tensor_x = torch.from_numpy(X_train_3ch)
train_tensor_y = torch.from_numpy(y_train).long()
test_tensor_x  = torch.from_numpy(X_test_3ch)
test_tensor_y  = torch.from_numpy(y_test).long()

del X_train_3ch, X_test_3ch; gc.collect()

train_ds = TensorDataset(train_tensor_x, train_tensor_y)
test_ds  = TensorDataset(test_tensor_x, test_tensor_y)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                          num_workers=2, pin_memory=True, drop_last=True)
test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False,
                          num_workers=2, pin_memory=True)

print(f"Train batches: {len(train_loader)}  |  Test batches: {len(test_loader)}")


# ═══════════════════════════════════════════════════════════════════
#  5. DATA AUGMENTATION (applied during training only)
# ═══════════════════════════════════════════════════════════════════
train_augment = T.Compose([
    T.RandomHorizontalFlip(p=0.5),
    T.RandomVerticalFlip(p=0.5),
    T.RandomRotation(degrees=20),
    T.RandomAffine(degrees=0, translate=(0.08, 0.08), scale=(0.92, 1.08)),
    T.RandomErasing(p=0.25, scale=(0.02, 0.15)),
    T.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0)),
])


def mixup_data(x, y, alpha=MIXUP_ALPHA):
    """Mixup: blend two random samples and their labels."""
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.0
    idx = torch.randperm(x.size(0)).to(x.device)
    mixed_x = lam * x + (1 - lam) * x[idx]
    y_a, y_b = y, y[idx]
    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    """Combined loss for mixup."""
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


# ═══════════════════════════════════════════════════════════════════
#  6. MODEL BUILDERS WITH LAYER FREEZING
# ═══════════════════════════════════════════════════════════════════

def freeze_backbone(model, freeze_ratio=FREEZE_RATIO):
    """Freeze the first freeze_ratio% of model parameters."""
    params = list(model.parameters())
    n_freeze = int(len(params) * freeze_ratio)
    for i, param in enumerate(params):
        if i < n_freeze:
            param.requires_grad = False
    frozen = sum(1 for p in model.parameters() if not p.requires_grad)
    total  = sum(1 for p in model.parameters())
    print(f"    Frozen: {frozen}/{total} parameter groups ({frozen/total:.0%})")


def build_resnet18(num_classes=NUM_CLASSES):
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(in_features, num_classes)
    )
    freeze_backbone(model)
    return model


def build_resnet34(num_classes=NUM_CLASSES):
    model = models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(in_features, num_classes)
    )
    freeze_backbone(model)
    return model


def build_efficientnet(num_classes=NUM_CLASSES):
    model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(in_features, num_classes)
    )
    freeze_backbone(model)
    return model


# ═══════════════════════════════════════════════════════════════════
#  7. TRAINING FUNCTION (with all improvements)
# ═══════════════════════════════════════════════════════════════════

def train_model(model, model_name, save_path):
    model = model.to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_p   = sum(p.numel() for p in model.parameters())

    print(f"\n{'═'*70}")
    print(f"  Training: {model_name}")
    print(f"  Params: {total_p:,} total | {trainable:,} trainable ({trainable/total_p:.0%})")
    print(f"  Augmentation: Flip + Rotate + Affine + Erasing + Blur + Mixup")
    print(f"  Regularization: Dropout(0.5) + LabelSmooth({LABEL_SMOOTH}) + WD(1e-4)")
    print(f"{'═'*70}")

    # Label smoothing cross entropy
    criterion = nn.CrossEntropyLoss(weight=class_weights,
                                     label_smoothing=LABEL_SMOOTH)

    # Only optimize trainable parameters
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=LR, weight_decay=1e-4
    )

    # LR scheduler: warmup then cosine decay
    def lr_lambda(epoch):
        if epoch < WARMUP_EPOCHS:
            return (epoch + 1) / WARMUP_EPOCHS  # linear warmup
        progress = (epoch - WARMUP_EPOCHS) / max(1, EPOCHS - WARMUP_EPOCHS)
        return 0.5 * (1 + np.cos(np.pi * progress))  # cosine decay

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_val_loss = float("inf")
    best_val_acc  = 0.0
    patience_counter = 0
    best_state = None

    print(f"\n{'Ep':>3} {'TrLoss':>8} {'TrAcc':>7} {'VLoss':>8} {'VAcc':>7} {'LR':>10} {'Time':>5}")
    print("-" * 58)

    for epoch in range(EPOCHS):
        t0 = time.time()

        # ── TRAIN with augmentation + mixup ───────────────────
        model.train()
        running_loss, correct, total = 0.0, 0, 0

        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)

            # Apply augmentation
            X_batch = train_augment(X_batch)

            # Apply mixup with 50% probability
            use_mixup = np.random.random() < 0.5
            if use_mixup:
                X_batch, y_a, y_b, lam = mixup_data(X_batch, y_batch)

            optimizer.zero_grad()
            outputs = model(X_batch)

            if use_mixup:
                loss = mixup_criterion(criterion, outputs, y_a, y_b, lam)
            else:
                loss = criterion(outputs, y_batch)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            running_loss += loss.item() * X_batch.size(0)
            _, preds = outputs.max(1)
            if use_mixup:
                correct += (lam * (preds == y_a).sum().item()
                            + (1 - lam) * (preds == y_b).sum().item())
            else:
                correct += (preds == y_batch).sum().item()
            total += X_batch.size(0)

        train_loss = running_loss / total
        train_acc = correct / total

        # ── VALIDATE (no augmentation) ────────────────────────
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

        print(f"{epoch+1:3d} {train_loss:8.4f} {train_acc:6.1%} {val_loss:8.4f} "
              f"{val_acc:6.1%} {current_lr:10.2e} {elapsed:4.0f}s{marker}")

        scheduler.step()

        if patience_counter >= PATIENCE:
            print(f"\n⏹ Early stop at epoch {epoch+1}")
            break

    torch.save(best_state, save_path)
    print(f"\n✓ Best: {best_val_acc:.2%} | Saved: {save_path}")
    return history, best_val_acc


# ═══════════════════════════════════════════════════════════════════
#  8. TRAIN ALL 3 MODELS
# ═══════════════════════════════════════════════════════════════════
all_histories = {}
results = {}

print("\n" + "▓" * 70)
print("  ENSEMBLE V2 — IMPROVED TRAINING (Anti-Overfitting)")
print("▓" * 70)

for name, builder, path in [
    ("ResNet-18",       build_resnet18,    "ensemble_v2_resnet18.pth"),
    ("ResNet-34",       build_resnet34,    "ensemble_v2_resnet34.pth"),
    ("EfficientNet-B0", build_efficientnet,"ensemble_v2_efficientnet.pth"),
]:
    model = builder()
    hist, acc = train_model(model, name, path)
    key = name.lower().replace("-", "").replace(" ", "")
    all_histories[key] = hist
    results[name] = acc
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()


# ═══════════════════════════════════════════════════════════════════
#  9. ENSEMBLE EVALUATION (Soft Voting)
# ═══════════════════════════════════════════════════════════════════
print("\n" + "▓" * 70)
print("  ENSEMBLE V2 — SOFT VOTING EVALUATION")
print("▓" * 70)

configs = [
    ("ResNet-18",       build_resnet18,    "ensemble_v2_resnet18.pth"),
    ("ResNet-34",       build_resnet34,    "ensemble_v2_resnet34.pth"),
    ("EfficientNet-B0", build_efficientnet,"ensemble_v2_efficientnet.pth"),
]

loaded_models = []
for name, builder, path in configs:
    m = builder().to(device)
    m.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    m.eval()
    loaded_models.append((name, m))
    print(f"  ✓ Loaded {name}")

ensemble_correct = 0
ensemble_total = 0
individual_correct = {name: 0 for name, _ in loaded_models}

with torch.no_grad():
    for X_batch, y_batch in test_loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        all_probs = []
        for name, m in loaded_models:
            output = m(X_batch)
            probs = torch.softmax(output, dim=1)
            all_probs.append(probs)
            _, preds = output.max(1)
            individual_correct[name] += (preds == y_batch).sum().item()

        avg_probs = torch.stack(all_probs).mean(dim=0)
        _, ensemble_preds = avg_probs.max(1)
        ensemble_correct += (ensemble_preds == y_batch).sum().item()
        ensemble_total += y_batch.size(0)

ensemble_acc = ensemble_correct / ensemble_total

print(f"\n{'='*55}")
print(f"  RESULTS — V2 vs V1 vs Original")
print(f"{'='*55}")
for name, _ in loaded_models:
    acc = individual_correct[name] / ensemble_total
    print(f"  {name:<20s}: {acc:7.2%}")
print(f"\n  ★ Ensemble V2 (Soft Voting) : {ensemble_acc:7.2%}")
print(f"    Ensemble V1              :  94.38%")
print(f"    Original WaferCNN        :  91.70%")
improvement_v1 = (ensemble_acc - 0.9438) * 100
improvement_og = (ensemble_acc - 0.917) * 100
print(f"    Improvement over V1      : {improvement_v1:+.1f}pp")
print(f"    Improvement over Original: {improvement_og:+.1f}pp")


# ═══════════════════════════════════════════════════════════════════
#  10. SAVE & PLOT
# ═══════════════════════════════════════════════════════════════════
ensemble_data = {
    "histories": all_histories,
    "individual_accuracies": {n: individual_correct[n] / ensemble_total
                              for n, _ in loaded_models},
    "ensemble_v2_accuracy": ensemble_acc,
    "ensemble_v1_accuracy": 0.9438,
    "original_accuracy": 0.917,
    "improvements": {
        "v2_label_smoothing": LABEL_SMOOTH,
        "v2_mixup_alpha": MIXUP_ALPHA,
        "v2_freeze_ratio": FREEZE_RATIO,
        "v2_dropout": 0.5,
        "v2_lr": LR,
        "v2_warmup_epochs": WARMUP_EPOCHS,
    }
}
with open("ensemble_v2_history.json", "w") as f:
    json.dump(ensemble_data, f, indent=2)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Training curves
fig, axes = plt.subplots(2, 3, figsize=(18, 10))
colors = {"resnet18": "#e74c3c", "resnet34": "#3498db", "efficientnet": "#2ecc71"}
titles = {"resnet18": "ResNet-18", "resnet34": "ResNet-34", "efficientnet": "EfficientNet-B0"}

for col, (key, hist) in enumerate(all_histories.items()):
    ep = range(1, len(hist["train_loss"]) + 1)
    axes[0, col].plot(ep, hist["train_loss"], "-", label="Train", color=colors.get(key, "gray"), alpha=0.7)
    axes[0, col].plot(ep, hist["val_loss"], "--", label="Val", color=colors.get(key, "gray"))
    axes[0, col].set_title(f"{titles.get(key, key)} — Loss", fontweight="bold")
    axes[0, col].set_xlabel("Epoch"); axes[0, col].set_ylabel("Loss")
    axes[0, col].legend(); axes[0, col].grid(True, alpha=0.3)

    axes[1, col].plot(ep, hist["train_acc"], "-", label="Train", color=colors.get(key, "gray"), alpha=0.7)
    axes[1, col].plot(ep, hist["val_acc"], "--", label="Val", color=colors.get(key, "gray"))
    axes[1, col].set_title(f"{titles.get(key, key)} — Accuracy", fontweight="bold")
    axes[1, col].set_xlabel("Epoch"); axes[1, col].set_ylabel("Accuracy")
    axes[1, col].legend(); axes[1, col].grid(True, alpha=0.3)
    axes[1, col].set_ylim(0.5, 1.02)

fig.suptitle(f"Ensemble V2 Training Curves  |  Ensemble Acc: {ensemble_acc:.2%}", fontsize=16, fontweight="bold")
plt.tight_layout()
plt.savefig("ensemble_v2_training_curves.png", dpi=150, bbox_inches="tight")
print("Saved: ensemble_v2_training_curves.png")

# Comparison bar chart
fig2, ax = plt.subplots(figsize=(12, 5))
names = ["Original\nWaferCNN", "Ensemble V1\n(Step 9)"]
accs  = [0.917, 0.9438]
bar_colors = ["#95a5a6", "#bdc3c7"]

for name, _ in loaded_models:
    names.append(f"V2\n{name}")
    accs.append(individual_correct[name] / ensemble_total)
    bar_colors.append(colors.get(name.lower().replace("-","").replace(" ",""), "#7f8c8d"))

names.append("★ Ensemble V2\n(Soft Voting)")
accs.append(ensemble_acc)
bar_colors.append("#f39c12")

bars = ax.bar(names, accs, color=bar_colors, edgecolor="white", linewidth=1.5)
for bar, a in zip(bars, accs):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003,
            f"{a:.2%}", ha="center", fontweight="bold", fontsize=10)

ax.set_ylim(0.88, 1.02)
ax.set_ylabel("Accuracy", fontsize=12)
ax.set_title("V2 vs V1 vs Original — Accuracy Comparison", fontsize=14, fontweight="bold")
ax.axhline(y=0.917, color="#95a5a6", linestyle="--", alpha=0.4, label="Original baseline")
ax.axhline(y=0.9438, color="#bdc3c7", linestyle="--", alpha=0.4, label="V1 ensemble")
ax.legend(); ax.grid(axis="y", alpha=0.3)
ax.spines[["top", "right"]].set_visible(False)

plt.tight_layout()
plt.savefig("ensemble_v2_comparison.png", dpi=150, bbox_inches="tight")
print("Saved: ensemble_v2_comparison.png")

# Final summary
print(f"\n{'═'*60}")
print("STEP 9v2 COMPLETE — Improved Ensemble Training Done!")
print(f"{'═'*60}")
print(f"\n  Files to download:")
print(f"    ensemble_v2_resnet18.pth")
print(f"    ensemble_v2_resnet34.pth")
print(f"    ensemble_v2_efficientnet.pth")
print(f"    ensemble_v2_history.json")
print(f"    ensemble_v2_training_curves.png")
print(f"    ensemble_v2_comparison.png")
print(f"\n⬇️  Download all 6 files back to your laptop!")
