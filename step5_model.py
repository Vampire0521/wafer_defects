import numpy as np
import json
import os
import torch
import torch.nn as nn

print(f"PyTorch version : {torch.__version__}")
print(f"CUDA available  : {torch.cuda.is_available()}")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device    : {device}")

# ── Config ──────────────────────────────────────────────────────────
IMG_SIZE    = 64
NUM_CLASSES = 8
MODEL_FILE  = "wafer_cnn_model.pth"

# ── Load label map ──────────────────────────────────────────────────
with open("label_map.json") as f:
    lm = json.load(f)
labels = [lm["idx_to_label"][str(i)] for i in range(NUM_CLASSES)]
print(f"Classes ({NUM_CLASSES}): {labels}")

# ═══════════════════════════════════════════════════════════════════
#  CNN ARCHITECTURE
# ═══════════════════════════════════════════════════════════════════
class WaferCNN(nn.Module):
    """
    Lightweight CNN for wafer map defect classification.

    Architecture:
        Conv2D(32) → BN → ReLU → MaxPool
        Conv2D(64) → BN → ReLU → MaxPool
        Conv2D(128) → BN → ReLU → MaxPool
        GlobalAveragePooling2D
        Dense(128) → Dropout(0.5)
        Dense(8, softmax)
    """

    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()

        # Block 1
        self.block1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        # Block 2
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        # Block 3
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        # Classifier head
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),      # Global Average Pooling
            nn.Flatten(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.classifier(x)
        return x

# ── Build model ─────────────────────────────────────────────────────
model = WaferCNN(NUM_CLASSES).to(device)

# ── Print summary ───────────────────────────────────────────────────
print(f"\n{'='*60}")
print("MODEL ARCHITECTURE")
print(f"{'='*60}")
print(model)

total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"\nTotal params     : {total_params:,}")
print(f"Trainable params : {trainable_params:,}")
print(f"Model size (est) : {total_params * 4 / 1e6:.2f} MB (float32)")

# ── Sanity check with dummy data ────────────────────────────────────
model.eval()
# PyTorch uses (N, C, H, W) format — channel first
dummy = torch.randn(2, 1, IMG_SIZE, IMG_SIZE).to(device)

with torch.no_grad():
    output = model(dummy)
    probs = torch.softmax(output, dim=1)

print(f"\nSanity check:")
print(f"  Input shape  : {tuple(dummy.shape)}  (N, C, H, W)")
print(f"  Output shape : {tuple(output.shape)} (N, classes)")
print(f"  Softmax sums : {probs.sum(dim=1).cpu().numpy()}")
preds = probs.argmax(dim=1).cpu().numpy()
print(f"  Predictions  : {preds} → {[labels[i] for i in preds]}")

# ── Save the untrained model ───────────────────────────────────────
torch.save({
    "model_state_dict": model.state_dict(),
    "num_classes": NUM_CLASSES,
    "img_size": IMG_SIZE,
    "architecture": "WaferCNN",
}, MODEL_FILE)

file_kb = os.path.getsize(MODEL_FILE) / 1e3
print(f"\nModel saved: {MODEL_FILE} ({file_kb:.1f} KB)")

print(f"\n{'='*60}")
print("STEP 5 COMPLETE — Model architecture defined & saved!")
print(f"{'='*60}")
