"""
═══════════════════════════════════════════════════════════════════
  Wafer Defect Detection — Inference Pipeline (Step 8)
═══════════════════════════════════════════════════════════════════
  Usage:
    python step8_inference.py                      # demo on test set
    python step8_inference.py path/to/wafer.npy    # predict single file
═══════════════════════════════════════════════════════════════════
"""
import numpy as np
import json
import os
import sys
import torch
import torch.nn as nn
from skimage.transform import resize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Config ──────────────────────────────────────────────────────────
IMG_SIZE    = 64
NUM_CLASSES = 8
MODEL_FILE  = "best_model.pth"

# ── Model definition ───────────────────────────────────────────────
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


class WaferDefectPredictor:
    """
    End-to-end inference pipeline for wafer defect classification.

    Example:
        predictor = WaferDefectPredictor()
        result = predictor.predict(wafer_map_2d_array)
        print(result)
        # {'label': 'Edge-Ring', 'class_id': 3, 'confidence': 0.97,
        #  'all_probs': {'Center': 0.01, 'Donut': 0.0, ...}}
    """

    def __init__(self, model_path=MODEL_FILE, label_map_path="label_map.json"):
        # Load label map
        with open(label_map_path) as f:
            lm = json.load(f)
        self.idx_to_label = {int(k): v for k, v in lm["idx_to_label"].items()}
        self.label_to_idx = {v: int(k) for k, v in lm["idx_to_label"].items()}
        self.label_names = [self.idx_to_label[i] for i in range(NUM_CLASSES)]

        # Load model
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = WaferCNN(NUM_CLASSES).to(self.device)
        self.model.load_state_dict(
            torch.load(model_path, map_location=self.device, weights_only=True)
        )
        self.model.eval()
        print(f"✓ Model loaded from {model_path} (device: {self.device})")

    def preprocess(self, wafer_map):
        """Preprocess a raw 2D wafer map for inference."""
        img = wafer_map.astype(np.float32)

        # Resize to model input size
        img = resize(img, (IMG_SIZE, IMG_SIZE),
                     mode="constant", anti_aliasing=True, preserve_range=True)

        # Normalize to [0, 1]
        vmax = img.max()
        if vmax > 0:
            img /= vmax

        # Shape: (1, 1, H, W) — batch, channel, height, width
        tensor = torch.from_numpy(img).float().unsqueeze(0).unsqueeze(0).to(self.device)
        return tensor

    def predict(self, wafer_map):
        """
        Predict defect type for a single wafer map.

        Args:
            wafer_map: 2D numpy array (any size)

        Returns:
            dict with 'label', 'class_id', 'confidence', 'all_probs'
        """
        tensor = self.preprocess(wafer_map)

        with torch.no_grad():
            output = self.model(tensor)
            probs = torch.softmax(output, dim=1).cpu().numpy()[0]

        pred_idx = int(probs.argmax())
        return {
            "label": self.idx_to_label[pred_idx],
            "class_id": pred_idx,
            "confidence": float(probs[pred_idx]),
            "all_probs": {self.idx_to_label[i]: float(probs[i])
                          for i in range(NUM_CLASSES)},
        }

    def predict_batch(self, wafer_maps):
        """
        Predict defect types for a batch of wafer maps.

        Args:
            wafer_maps: list of 2D numpy arrays

        Returns:
            list of prediction dicts
        """
        return [self.predict(wm) for wm in wafer_maps]

    def predict_and_visualize(self, wafer_map, save_path=None):
        """Predict and create a visualization with probabilities."""
        result = self.predict(wafer_map)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4),
                                        gridspec_kw={"width_ratios": [1, 1.5]})

        # Wafer map
        ax1.imshow(wafer_map, cmap="inferno", interpolation="nearest")
        ax1.set_title(f"Prediction: {result['label']}\n"
                      f"Confidence: {result['confidence']:.1%}",
                      fontsize=13, fontweight="bold",
                      color="green" if result["confidence"] > 0.8 else "orange")
        ax1.axis("off")

        # Probability bar chart
        probs = result["all_probs"]
        colors = ["#2ecc71" if name == result["label"] else "#bdc3c7"
                  for name in self.label_names]
        bars = ax2.barh(self.label_names, [probs[n] for n in self.label_names],
                        color=colors, edgecolor="white")
        ax2.set_xlabel("Probability")
        ax2.set_title("Class Probabilities", fontsize=13, fontweight="bold")
        ax2.set_xlim(0, 1.05)
        ax2.spines[["top", "right"]].set_visible(False)
        for bar, name in zip(bars, self.label_names):
            p = probs[name]
            if p > 0.02:
                ax2.text(p + 0.01, bar.get_y() + bar.get_height()/2,
                         f"{p:.1%}", va="center", fontsize=9)

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"Saved: {save_path}")
        plt.close()
        return result


# ═══════════════════════════════════════════════════════════════════
#  DEMO / CLI
# ═══════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    predictor = WaferDefectPredictor()

    # If a .npy file path is provided, predict on it
    if len(sys.argv) > 1:
        fpath = sys.argv[1]
        print(f"\nLoading wafer map from: {fpath}")
        wafer_map = np.load(fpath)
        result = predictor.predict_and_visualize(
            wafer_map, save_path="inference_result.png"
        )
        print(f"\n  Prediction : {result['label']}")
        print(f"  Confidence : {result['confidence']:.1%}")
        print(f"  All probs  :")
        for name, prob in sorted(result["all_probs"].items(),
                                  key=lambda x: -x[1]):
            bar = "█" * int(prob * 30)
            print(f"    {name:<12s}: {prob:6.1%}  {bar}")

    else:
        # Demo: pick 5 random test samples
        print("\nDemo mode — predicting on 5 random test samples …")
        data = np.load("wafer_split.npz")
        X_test = data["X_test"]   # (N, 64, 64, 1)
        y_test = data["y_test"]

        np.random.seed(42)
        indices = np.random.choice(len(y_test), 5, replace=False)

        fig, axes = plt.subplots(1, 5, figsize=(20, 4))
        print(f"\n{'Sample':<8} {'True':<12} {'Predicted':<12} {'Conf':>6} {'Match'}")
        print("-" * 50)

        for i, idx in enumerate(indices):
            wmap = X_test[idx, :, :, 0]
            result = predictor.predict(wmap)
            true_label = predictor.idx_to_label[y_test[idx]]
            match = "✓" if result["label"] == true_label else "✗"

            print(f"  #{idx:<5d} {true_label:<12s} {result['label']:<12s} "
                  f"{result['confidence']:5.1%}  {match}")

            axes[i].imshow(wmap, cmap="inferno", interpolation="nearest")
            color = "green" if match == "✓" else "red"
            axes[i].set_title(f"True: {true_label}\nPred: {result['label']} "
                              f"({result['confidence']:.0%})",
                              fontsize=9, color=color, fontweight="bold")
            axes[i].axis("off")

        fig.suptitle("Inference Pipeline Demo — 5 Random Test Samples",
                     fontsize=14, fontweight="bold")
        plt.tight_layout()
        plt.savefig("inference_demo.png", dpi=150, bbox_inches="tight")
        print(f"\nSaved: inference_demo.png")

        print(f"\n{'='*55}")
        print("STEP 8 COMPLETE — Inference Pipeline Ready!")
        print(f"{'='*55}")
        print(f"\nUsage examples:")
        print(f"  # In Python:")
        print(f"  from step8_inference import WaferDefectPredictor")
        print(f"  predictor = WaferDefectPredictor()")
        print(f"  result = predictor.predict(wafer_map_2d_array)")
        print(f"")
        print(f"  # From command line:")
        print(f"  python step8_inference.py wafer.npy")
