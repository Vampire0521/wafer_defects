"""
Extract a small subset of test samples for the Streamlit demo.
This avoids needing the full 226MB wafer_split.npz on deployment.
Run once locally, then commit demo_test_samples.npz to the repo.
"""
import numpy as np

print("Loading wafer_split.npz ...")
data = np.load("wafer_split.npz")
X_test = data["X_test"]
y_test = data["y_test"]
print(f"  Full test set: {X_test.shape[0]} samples, shape={X_test.shape}")

# Take 500 random samples (ensuring all classes are represented)
np.random.seed(42)
n_samples = 500

# Stratified sampling: pick proportionally from each class
unique_classes = np.unique(y_test)
selected_indices = []

for cls in unique_classes:
    cls_indices = np.where(y_test == cls)[0]
    # Proportional allocation, minimum 5 per class
    n_cls = max(5, int(n_samples * len(cls_indices) / len(y_test)))
    chosen = np.random.choice(cls_indices, min(n_cls, len(cls_indices)), replace=False)
    selected_indices.extend(chosen)

selected_indices = np.array(selected_indices)
np.random.shuffle(selected_indices)

# Trim to exactly n_samples if we overshot
if len(selected_indices) > n_samples:
    selected_indices = selected_indices[:n_samples]

X_demo = X_test[selected_indices]
y_demo = y_test[selected_indices]

print(f"  Demo subset: {X_demo.shape[0]} samples")
for cls in unique_classes:
    count = np.sum(y_demo == cls)
    print(f"    Class {cls}: {count} samples")

np.savez_compressed("demo_test_samples.npz", X_test=X_demo, y_test=y_demo)

import os
size_mb = os.path.getsize("demo_test_samples.npz") / 1e6
print(f"\nSaved: demo_test_samples.npz ({size_mb:.1f} MB)")
print("Done! You can now commit this file to git.")
