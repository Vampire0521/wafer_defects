import numpy as np
import json
import os
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# ── Config ──────────────────────────────────────────────────────────
IMG_SIZE    = 64
NUM_CLASSES = 8
MODEL_FILE  = "best_model.pth"

# ── 1. Load label map ──────────────────────────────────────────────
with open("label_map.json") as f:
    lm = json.load(f)
idx_to_label = {int(k): v for k, v in lm["idx_to_label"].items()}
label_names = [idx_to_label[i] for i in range(NUM_CLASSES)]
print(f"Classes: {label_names}")

# ── 2. Load test data ──────────────────────────────────────────────
print("Loading test data …")
data = np.load("wafer_split.npz")
X_test = data["X_test"]   # (N, 64, 64, 1)
y_test = data["y_test"]

# Convert to PyTorch: channel first (N, 1, H, W)
X_test_pt = np.transpose(X_test, (0, 3, 1, 2))
print(f"Test samples: {X_test.shape[0]:,}")

# ── 3. Model definition (same as training) ─────────────────────────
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

# ── 4. Load trained weights ────────────────────────────────────────
print("Loading trained model …")
model = WaferCNN(NUM_CLASSES)
model.load_state_dict(torch.load(MODEL_FILE, map_location="cpu", weights_only=True))
model.eval()
print("Model loaded ✓")

# ── 5. Run inference on test set ────────────────────────────────────
print("Running inference …")
BATCH = 256
all_preds = []

with torch.no_grad():
    for i in range(0, len(X_test_pt), BATCH):
        batch = torch.from_numpy(X_test_pt[i:i+BATCH])
        outputs = model(batch)
        preds = outputs.argmax(dim=1).numpy()
        all_preds.append(preds)

y_pred = np.concatenate(all_preds)
accuracy = (y_pred == y_test).mean()
print(f"\nOverall Test Accuracy: {accuracy:.1%}")

# ── 6. Classification Report ───────────────────────────────────────
print(f"\n{'='*65}")
print("CLASSIFICATION REPORT")
print(f"{'='*65}")
report = classification_report(y_test, y_pred, target_names=label_names, digits=3)
print(report)

# Save report to text file
with open("classification_report.txt", "w") as f:
    f.write(f"Overall Test Accuracy: {accuracy:.4f}\n\n")
    f.write(report)
print("Saved: classification_report.txt")

# ── 7. Confusion Matrix Heatmap ────────────────────────────────────
cm = confusion_matrix(y_test, y_pred)
cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7))

# Raw counts
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=label_names, yticklabels=label_names, ax=ax1)
ax1.set_xlabel("Predicted", fontsize=12)
ax1.set_ylabel("Actual", fontsize=12)
ax1.set_title("Confusion Matrix (Counts)", fontsize=14, fontweight="bold")

# Percentages
sns.heatmap(cm_pct, annot=True, fmt=".1f", cmap="Oranges",
            xticklabels=label_names, yticklabels=label_names, ax=ax2)
ax2.set_xlabel("Predicted", fontsize=12)
ax2.set_ylabel("Actual", fontsize=12)
ax2.set_title("Confusion Matrix (% per class)", fontsize=14, fontweight="bold")

fig.suptitle(f"WaferCNN Test Results — Accuracy: {accuracy:.1%}",
             fontsize=16, fontweight="bold")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150, bbox_inches="tight")
print("Saved: confusion_matrix.png")

# ── 8. Per-class accuracy bar chart ────────────────────────────────
per_class_acc = cm.diagonal() / cm.sum(axis=1)
fig, ax = plt.subplots(figsize=(10, 5))
colors = ["#e74c3c" if a < 0.85 else "#2ecc71" for a in per_class_acc]
bars = ax.bar(label_names, per_class_acc, color=colors, edgecolor="white", linewidth=1.5)
ax.axhline(y=accuracy, color="#3498db", linestyle="--", linewidth=2,
           label=f"Overall: {accuracy:.1%}")
ax.set_ylabel("Accuracy", fontsize=12)
ax.set_title("Per-Class Accuracy", fontsize=14, fontweight="bold")
ax.set_ylim(0, 1.05)
ax.legend(fontsize=11)
ax.spines[["top", "right"]].set_visible(False)
for bar, acc in zip(bars, per_class_acc):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
            f"{acc:.1%}", ha="center", fontsize=10, fontweight="bold")
plt.tight_layout()
plt.savefig("per_class_accuracy.png", dpi=150, bbox_inches="tight")
print("Saved: per_class_accuracy.png")

# ── 9. Misclassified examples gallery ──────────────────────────────
misclassified = np.where(y_pred != y_test)[0]
n_show = min(15, len(misclassified))
if n_show > 0:
    sample_idx = np.random.RandomState(42).choice(misclassified, n_show, replace=False)
    cols = 5
    rows = (n_show + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(15, 3 * rows))
    axes = axes.flatten() if n_show > 1 else [axes]

    for i, idx in enumerate(sample_idx):
        ax = axes[i]
        ax.imshow(X_test[idx, :, :, 0], cmap="inferno", interpolation="nearest")
        true_label = idx_to_label[y_test[idx]]
        pred_label = idx_to_label[y_pred[idx]]
        ax.set_title(f"True: {true_label}\nPred: {pred_label}",
                     fontsize=9, color="red", fontweight="bold")
        ax.axis("off")

    # Hide unused axes
    for j in range(i + 1, len(axes)):
        axes[j].axis("off")

    fig.suptitle(f"Misclassified Examples ({len(misclassified)} total errors out of {len(y_test)})",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig("misclassified_gallery.png", dpi=150, bbox_inches="tight")
    print("Saved: misclassified_gallery.png")

# ── 10. Summary ────────────────────────────────────────────────────
print(f"\n{'='*60}")
print("STEP 7 COMPLETE!")
print(f"{'='*60}")
print(f"  Overall accuracy   : {accuracy:.1%}")
print(f"  Total test samples : {len(y_test):,}")
print(f"  Correct            : {(y_pred == y_test).sum():,}")
print(f"  Misclassified      : {len(misclassified):,}")
print(f"\nBest class   : {label_names[per_class_acc.argmax()]} ({per_class_acc.max():.1%})")
print(f"Worst class  : {label_names[per_class_acc.argmin()]} ({per_class_acc.min():.1%})")
print(f"\nFiles saved:")
print(f"  classification_report.txt")
print(f"  confusion_matrix.png")
print(f"  per_class_accuracy.png")
print(f"  misclassified_gallery.png")
