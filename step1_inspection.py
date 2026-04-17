import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pickle
import sys

# ── Compatibility shim for older pandas pickle files ────────────────
# The LSWMD.pkl was saved with an older pandas that had pandas.indexes;
# remap it so modern pandas can unpickle it.
import pandas.core.indexes as _idx
sys.modules["pandas.indexes"] = _idx
sys.modules["pandas.indexes.numeric"] = _idx.numeric if hasattr(_idx, "numeric") else _idx

# ── 1. Load the dataset ─────────────────────────────────────────────
# The file was pickled with Python 2 / old pandas, so we use latin1 encoding.
with open("LSWMD.pkl", "rb") as f:
    df = pickle.load(f, encoding="latin1")

# ── 2. Basic info ───────────────────────────────────────────────────
print("=" * 50)
print("DATASET OVERVIEW")
print("=" * 50)
print(f"Shape : {df.shape}")
print(f"Columns: {list(df.columns)}")
print()
df.info(memory_usage="deep")
print()
print(f"Memory usage: {df.memory_usage(deep=True).sum() / 1e6:.2f} MB")
print("=" * 50)

# ── 3. Filter rows with a known failure type (exclude 'none') ──────
# failureType is stored as array([['Label']]) — extract the inner string.
def extract_label(x):
    if isinstance(x, np.ndarray):
        if x.size > 0:
            return str(x.flat[0])      # first element, regardless of shape
        return ""                       # empty array → unknown
    return str(x)

df["failureLabel"] = df["failureType"].apply(extract_label)

known_failures = df[
    (df["failureLabel"] != "none") & (df["failureLabel"] != "")
].reset_index(drop=True)
print(f"\nRows with known failure type: {len(known_failures)}")
print(f"Unique failure labels:       {known_failures['failureLabel'].unique()}")

# ── 4. Sample 5 random wafer maps and plot ──────────────────────────
sample = known_failures.sample(n=5, random_state=42)

fig, axes = plt.subplots(1, 5, figsize=(20, 4))

for ax, (_, row) in zip(axes, sample.iterrows()):
    ax.imshow(row["waferMap"], cmap="inferno", interpolation="nearest")
    ax.set_title(row["failureLabel"], fontsize=12, fontweight="bold")
    ax.axis("off")

fig.suptitle("5 Random Wafer Maps with Known Failure Types", fontsize=15, fontweight="bold")
plt.tight_layout()
plt.savefig("wafer_samples.png", dpi=150, bbox_inches="tight")
plt.show()

print("\nPlot saved as wafer_samples.png")
