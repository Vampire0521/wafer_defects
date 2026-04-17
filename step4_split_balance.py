import numpy as np
import json
import os
from sklearn.model_selection import train_test_split
from scipy.ndimage import rotate, shift
import matplotlib.pyplot as plt

# ── Config ──────────────────────────────────────────────────────────
INPUT_FILE   = "wafer_processed.npz"
OUTPUT_FILE  = "wafer_split.npz"
TEST_SIZE    = 0.20
RANDOM_STATE = 42
TARGET_PER_CLASS = 5000   # augment minority classes up to this count

# ── 1. Load preprocessed data ──────────────────────────────────────
print("Loading preprocessed data …")
data = np.load(INPUT_FILE)
X, y = data["X"], data["y"]

with open("label_map.json") as f:
    lm = json.load(f)
idx_to_label = {int(k): v for k, v in lm["idx_to_label"].items()}

print(f"X: {X.shape}  y: {y.shape}")

# ── 2. Show original class distribution ─────────────────────────────
print(f"\n{'='*55}")
print("ORIGINAL CLASS DISTRIBUTION")
print(f"{'='*55}")
unique, counts = np.unique(y, return_counts=True)
for u, c in zip(unique, counts):
    bar = "█" * int(c / max(counts) * 30)
    print(f"  {u} {idx_to_label[u]:<12s} : {c:>6,}  {bar}")

# ── 3. Stratified train / test split ────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
)

print(f"\nTrain: {X_train.shape[0]:,}  |  Test: {X_test.shape[0]:,}")

# ── 4. Data augmentation for minority classes ───────────────────────
def augment_image(img):
    """Apply random augmentations to a single wafer map (H, W, 1)."""
    aug = img.copy()
    choice = np.random.randint(4)

    if choice == 0:
        # Random rotation (±15°)
        angle = np.random.uniform(-15, 15)
        aug[:, :, 0] = rotate(aug[:, :, 0], angle, reshape=False,
                               mode="constant", cval=0)
    elif choice == 1:
        # Horizontal flip
        aug = aug[:, ::-1, :]
    elif choice == 2:
        # Vertical flip
        aug = aug[::-1, :, :]
    elif choice == 3:
        # Small random shift (±3 px)
        dx, dy = np.random.randint(-3, 4, size=2)
        aug[:, :, 0] = shift(aug[:, :, 0], [dy, dx], mode="constant", cval=0)

    # Re-clip to [0, 1]
    return np.clip(aug, 0, 1)

print(f"\nAugmenting minority classes (target ≈ {TARGET_PER_CLASS} per class) …")

X_aug_list = [X_train]
y_aug_list = [y_train]

train_unique, train_counts = np.unique(y_train, return_counts=True)

for cls, cnt in zip(train_unique, train_counts):
    needed = TARGET_PER_CLASS - cnt
    if needed <= 0:
        print(f"  {idx_to_label[cls]:<12s}: {cnt:,} (no augmentation needed)")
        continue

    # Get all training samples of this class
    cls_indices = np.where(y_train == cls)[0]
    new_X = []
    new_y = []

    for i in range(needed):
        src_idx = cls_indices[i % len(cls_indices)]
        new_X.append(augment_image(X_train[src_idx]))
        new_y.append(cls)

    X_aug_list.append(np.array(new_X, dtype=np.float32))
    y_aug_list.append(np.array(new_y, dtype=np.int32))
    print(f"  {idx_to_label[cls]:<12s}: {cnt:,} → {cnt + needed:,}  (+{needed:,} augmented)")

X_train_bal = np.concatenate(X_aug_list, axis=0)
y_train_bal = np.concatenate(y_aug_list, axis=0)

# Shuffle the augmented training set
perm = np.random.RandomState(RANDOM_STATE).permutation(len(y_train_bal))
X_train_bal = X_train_bal[perm]
y_train_bal = y_train_bal[perm]

# ── 5. Show balanced distribution ───────────────────────────────────
print(f"\n{'='*55}")
print("BALANCED TRAIN CLASS DISTRIBUTION")
print(f"{'='*55}")
unique_b, counts_b = np.unique(y_train_bal, return_counts=True)
for u, c in zip(unique_b, counts_b):
    bar = "█" * int(c / max(counts_b) * 30)
    print(f"  {u} {idx_to_label[u]:<12s} : {c:>6,}  {bar}")

# ── 6. Compute class weights (for loss function) ───────────────────
total = len(y_train_bal)
n_classes = len(unique_b)
class_weights = {}
for u, c in zip(unique_b, counts_b):
    class_weights[int(u)] = total / (n_classes * c)

print(f"\nClass weights for loss function:")
for cls, w in class_weights.items():
    print(f"  {cls} ({idx_to_label[cls]:<12s}): {w:.4f}")

# ── 7. Save everything ─────────────────────────────────────────────
print(f"\nSaving to {OUTPUT_FILE} …")
np.savez_compressed(
    OUTPUT_FILE,
    X_train=X_train_bal,
    y_train=y_train_bal,
    X_test=X_test,
    y_test=y_test,
)

# Save class weights separately as JSON
weights_file = "class_weights.json"
with open(weights_file, "w") as f:
    json.dump(class_weights, f, indent=2)

file_size_mb = os.path.getsize(OUTPUT_FILE) / 1e6
print(f"Saved: {OUTPUT_FILE} ({file_size_mb:.1f} MB)")
print(f"Saved: {weights_file}")

# ── 8. Before / after comparison plot ───────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

labels = [idx_to_label[u] for u in unique]

# Before
axes[0].barh(labels, counts, color="#e74c3c", edgecolor="white")
axes[0].set_title("Before Balancing (Train)", fontsize=13, fontweight="bold")
axes[0].set_xlabel("Samples")
for i, c in enumerate(counts):
    axes[0].text(c + 50, i, f"{c:,}", va="center", fontsize=9)

# After
labels_b = [idx_to_label[u] for u in unique_b]
axes[1].barh(labels_b, counts_b, color="#2ecc71", edgecolor="white")
axes[1].set_title("After Balancing (Train)", fontsize=13, fontweight="bold")
axes[1].set_xlabel("Samples")
for i, c in enumerate(counts_b):
    axes[1].text(c + 50, i, f"{c:,}", va="center", fontsize=9)

for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)

fig.suptitle("Class Distribution: Before vs After Augmentation",
             fontsize=15, fontweight="bold")
plt.tight_layout()
plt.savefig("split_balance_comparison.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved: split_balance_comparison.png")

# ── Summary ─────────────────────────────────────────────────────────
print(f"\n{'='*55}")
print("STEP 4 COMPLETE!")
print(f"{'='*55}")
print(f"  Train (balanced) : {X_train_bal.shape}")
print(f"  Test (original)  : {X_test.shape}")
print(f"  Total train      : {len(y_train_bal):,}")
print(f"  Total test       : {len(y_test):,}")
