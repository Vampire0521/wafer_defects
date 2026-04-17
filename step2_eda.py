import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import pickle
import sys

# ── Compatibility shim ──────────────────────────────────────────────
import pandas.core.indexes as _idx
sys.modules["pandas.indexes"] = _idx
sys.modules["pandas.indexes.numeric"] = _idx.numeric if hasattr(_idx, "numeric") else _idx

# ── Load dataset ────────────────────────────────────────────────────
print("Loading LSWMD.pkl … (this takes a minute)")
with open("LSWMD.pkl", "rb") as f:
    df = pickle.load(f, encoding="latin1")

# ── Extract failure labels ──────────────────────────────────────────
def extract_label(x):
    if isinstance(x, np.ndarray) and x.size > 0:
        return str(x.flat[0])
    return ""

df["failureLabel"] = df["failureType"].apply(extract_label)

# Separate labeled vs unlabeled
labeled   = df[df["failureLabel"].isin(["none"])].shape[0]
unlabeled = df[df["failureLabel"] == ""].shape[0]
defects   = df[~df["failureLabel"].isin(["none", ""])].copy().reset_index(drop=True)

print(f"Total wafers       : {len(df):,}")
print(f"Labeled 'none'     : {labeled:,}")
print(f"Unlabeled (empty)  : {unlabeled:,}")
print(f"Known defect types : {len(defects):,}")

# ── 1. Class distribution bar chart ────────────────────────────────
class_counts = defects["failureLabel"].value_counts().sort_values(ascending=True)

fig, ax = plt.subplots(figsize=(10, 5))
colors = plt.cm.inferno(np.linspace(0.2, 0.85, len(class_counts)))
bars = ax.barh(class_counts.index, class_counts.values, color=colors, edgecolor="white")

for bar, count in zip(bars, class_counts.values):
    ax.text(bar.get_width() + 200, bar.get_y() + bar.get_height() / 2,
            f"{count:,}", va="center", fontsize=10, fontweight="bold")

ax.set_xlabel("Number of Samples", fontsize=12)
ax.set_title("Failure Type Distribution (Known Defects Only)", fontsize=14, fontweight="bold")
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig("eda_class_distribution.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved: eda_class_distribution.png")

# ── 2. Imbalance ratio ─────────────────────────────────────────────
print(f"\n{'='*50}")
print("CLASS IMBALANCE ANALYSIS")
print(f"{'='*50}")
for label, count in class_counts.items():
    pct = count / len(defects) * 100
    print(f"  {label:<12s} : {count:>6,}  ({pct:5.2f}%)")
ratio = class_counts.max() / class_counts.min()
print(f"\n  Imbalance ratio (max/min): {ratio:.1f}x")
print(f"  Most common  : {class_counts.idxmax()} ({class_counts.max():,})")
print(f"  Rarest       : {class_counts.idxmin()} ({class_counts.min():,})")

# ── 3. Wafer map dimensions analysis ───────────────────────────────
defects["map_rows"] = defects["waferMap"].apply(lambda m: m.shape[0])
defects["map_cols"] = defects["waferMap"].apply(lambda m: m.shape[1])

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].hist(defects["map_rows"], bins=40, color="#e74c3c", edgecolor="white", alpha=0.85)
axes[0].set_title("Wafer Map Height Distribution", fontsize=12, fontweight="bold")
axes[0].set_xlabel("Rows")
axes[0].set_ylabel("Count")

axes[1].hist(defects["map_cols"], bins=40, color="#3498db", edgecolor="white", alpha=0.85)
axes[1].set_title("Wafer Map Width Distribution", fontsize=12, fontweight="bold")
axes[1].set_xlabel("Columns")
axes[1].set_ylabel("Count")

for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)

plt.tight_layout()
plt.savefig("eda_wafer_dimensions.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved: eda_wafer_dimensions.png")

print(f"\n  Map size range: ({defects['map_rows'].min()}×{defects['map_cols'].min()}) "
      f"to ({defects['map_rows'].max()}×{defects['map_cols'].max()})")

# ── 4. Die size distribution per failure type ──────────────────────
fig, ax = plt.subplots(figsize=(10, 5))
failure_types = sorted(defects["failureLabel"].unique())

data_to_plot = [defects[defects["failureLabel"] == ft]["dieSize"].dropna().values
                for ft in failure_types]

bp = ax.boxplot(data_to_plot, labels=failure_types, patch_artist=True,
                medianprops=dict(color="black", linewidth=2))

box_colors = plt.cm.inferno(np.linspace(0.2, 0.85, len(failure_types)))
for patch, color in zip(bp["boxes"], box_colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.8)

ax.set_title("Die Size Distribution by Failure Type", fontsize=14, fontweight="bold")
ax.set_ylabel("Die Size")
ax.set_xticklabels(failure_types, rotation=30, ha="right")
ax.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.savefig("eda_dieSize_boxplot.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved: eda_dieSize_boxplot.png")

# ── 5. Visual gallery — 3 examples per failure type ────────────────
n_examples = 3
n_types = len(failure_types)

fig, axes = plt.subplots(n_types, n_examples, figsize=(3 * n_examples, 3 * n_types))

for row, ft in enumerate(failure_types):
    subset = defects[defects["failureLabel"] == ft]
    samples = subset.sample(n=min(n_examples, len(subset)), random_state=42)

    for col, (_, sample_row) in enumerate(samples.iterrows()):
        ax = axes[row, col]
        ax.imshow(sample_row["waferMap"], cmap="inferno", interpolation="nearest")
        ax.axis("off")
        if col == 0:
            ax.set_ylabel(ft, fontsize=12, fontweight="bold", rotation=0,
                          labelpad=80, va="center")

fig.suptitle("Wafer Map Gallery — 3 Examples per Failure Type",
             fontsize=16, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig("eda_wafer_gallery.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved: eda_wafer_gallery.png")

print(f"\n{'='*50}")
print("EDA COMPLETE — Step 2 finished!")
print(f"{'='*50}")
