import numpy as np
import pickle
import sys
import json
from skimage.transform import resize   # pip install scikit-image

# ── Compatibility shim ──────────────────────────────────────────────
import pandas.core.indexes as _idx
sys.modules["pandas.indexes"] = _idx
sys.modules["pandas.indexes.numeric"] = _idx.numeric if hasattr(_idx, "numeric") else _idx

# ── Config ──────────────────────────────────────────────────────────
IMG_SIZE = 64                    # resize all wafer maps to 64×64
OUTPUT_FILE = "wafer_processed.npz"

# ── 1. Load dataset ─────────────────────────────────────────────────
print("Loading LSWMD.pkl … (this takes a minute on Ryzen 3)")
with open("LSWMD.pkl", "rb") as f:
    df = pickle.load(f, encoding="latin1")
print(f"Loaded {len(df):,} rows")

# ── 2. Extract failure labels ───────────────────────────────────────
def extract_label(x):
    if isinstance(x, np.ndarray) and x.size > 0:
        return str(x.flat[0])
    return ""

df["failureLabel"] = df["failureType"].apply(extract_label)

# Keep only rows with a real defect label (not 'none', not empty)
defect_labels = ["Center", "Donut", "Edge-Loc", "Edge-Ring",
                 "Loc", "Near-full", "Random", "Scratch"]

defects = df[df["failureLabel"].isin(defect_labels)].reset_index(drop=True)
print(f"Rows with known defects: {len(defects):,}")

# Free memory — drop the huge original dataframe
del df

# ── 3. Build label map ──────────────────────────────────────────────
label_map = {name: idx for idx, name in enumerate(sorted(defect_labels))}
inv_label_map = {v: k for k, v in label_map.items()}

print("\nLabel mapping:")
for name, idx in label_map.items():
    count = (defects["failureLabel"] == name).sum()
    print(f"  {idx} → {name:<12s} ({count:,} samples)")

# ── 4. Resize, normalize & encode — batch processing ────────────────
N = len(defects)
X = np.empty((N, IMG_SIZE, IMG_SIZE, 1), dtype=np.float32)
y = np.empty(N, dtype=np.int32)

print(f"\nPreprocessing {N:,} wafer maps → {IMG_SIZE}×{IMG_SIZE} …")

batch_report = max(1, N // 10)  # report every 10%

for i in range(N):
    wmap = defects.iloc[i]["waferMap"].astype(np.float32)

    # Resize to fixed dimensions (anti_aliasing smooths the result)
    resized = resize(wmap, (IMG_SIZE, IMG_SIZE),
                     mode="constant", anti_aliasing=True,
                     preserve_range=True)

    # Normalize to [0, 1]
    vmax = resized.max()
    if vmax > 0:
        resized /= vmax

    X[i, :, :, 0] = resized
    y[i] = label_map[defects.iloc[i]["failureLabel"]]

    if (i + 1) % batch_report == 0:
        pct = (i + 1) / N * 100
        print(f"  {pct:5.1f}%  ({i + 1:,} / {N:,})")

# ── 5. Save processed data ──────────────────────────────────────────
print(f"\nSaving to {OUTPUT_FILE} …")
np.savez_compressed(OUTPUT_FILE, X=X, y=y)

# Also save the label map as JSON for easy reference
with open("label_map.json", "w") as f:
    json.dump({"label_to_idx": label_map, "idx_to_label": inv_label_map}, f, indent=2)

import os
file_size_mb = os.path.getsize(OUTPUT_FILE) / 1e6
print(f"Saved: {OUTPUT_FILE} ({file_size_mb:.1f} MB)")
print(f"Saved: label_map.json")

# ── 6. Summary ──────────────────────────────────────────────────────
print(f"\n{'='*50}")
print(f"PREPROCESSING COMPLETE — Step 3 finished!")
print(f"{'='*50}")
print(f"  X shape : {X.shape}   (samples, height, width, channels)")
print(f"  y shape : {y.shape}   (integer labels 0–{len(label_map)-1})")
print(f"  dtype   : X={X.dtype}, y={y.dtype}")
print(f"  X range : [{X.min():.3f}, {X.max():.3f}]")
print(f"  Classes : {len(label_map)}")

# Quick class check
unique, counts = np.unique(y, return_counts=True)
for u, c in zip(unique, counts):
    print(f"    {u} ({inv_label_map[u]:<12s}): {c:,}")
