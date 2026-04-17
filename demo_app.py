"""
═══════════════════════════════════════════════════════════════════
  Wafer Defect Detection — Interactive Demo (Streamlit)
═══════════════════════════════════════════════════════════════════
  Run with:   streamlit run demo_app.py
═══════════════════════════════════════════════════════════════════
"""
import numpy as np
import json
import torch
import torch.nn as nn
from skimage.transform import resize
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

# ── Config ──────────────────────────────────────────────────────────
IMG_SIZE    = 64
NUM_CLASSES = 8

# ── Model ───────────────────────────────────────────────────────────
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


@st.cache_resource
def load_model():
    model = WaferCNN(NUM_CLASSES)
    model.load_state_dict(
        torch.load("best_model.pth", map_location="cpu", weights_only=True)
    )
    model.eval()
    return model


@st.cache_data
def load_data():
    data = np.load("demo_test_samples.npz")
    with open("label_map.json") as f:
        lm = json.load(f)
    idx_to_label = {int(k): v for k, v in lm["idx_to_label"].items()}
    return data["X_test"], data["y_test"], idx_to_label


def predict(model, wafer_map):
    img = wafer_map.astype(np.float32)
    img = resize(img, (IMG_SIZE, IMG_SIZE), mode="constant",
                 anti_aliasing=True, preserve_range=True)
    vmax = img.max()
    if vmax > 0:
        img /= vmax
    tensor = torch.from_numpy(img).float().unsqueeze(0).unsqueeze(0)
    with torch.no_grad():
        output = model(tensor)
        probs = torch.softmax(output, dim=1).cpu().numpy()[0]
    return probs


# ── Defect descriptions ─────────────────────────────────────────────
DEFECT_INFO = {
    "Center":    "🎯 Defects clustered at wafer center — possible CVD or deposition issue",
    "Donut":     "🍩 Ring-shaped pattern in middle — spin coating or temp non-uniformity",
    "Edge-Loc":  "📍 Defects at specific edge location — handling damage or contamination",
    "Edge-Ring": "💍 Full ring of defects around edge — edge exposure or etch issue",
    "Loc":       "📌 Localized cluster anywhere — particle contamination",
    "Near-full": "🔴 Almost entire wafer defective — major process failure",
    "Random":    "🎲 Randomly scattered defects — general contamination",
    "Scratch":   "✏️ Linear scratch marks — mechanical handling damage",
}

DEFECT_COLORS = {
    "Center": "#3498db", "Donut": "#9b59b6", "Edge-Loc": "#e67e22",
    "Edge-Ring": "#2ecc71", "Loc": "#e74c3c", "Near-full": "#1abc9c",
    "Random": "#f39c12", "Scratch": "#34495e",
}


# ═══════════════════════════════════════════════════════════════════
#  STREAMLIT APP
# ═══════════════════════════════════════════════════════════════════
st.set_page_config(page_title="Wafer Defect Detector", page_icon="🔬", layout="wide")

# ── Custom CSS ──────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-title {
        text-align: center;
        font-size: 2.5em;
        font-weight: 700;
        background: linear-gradient(120deg, #2980b9, #8e44ad);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0;
    }
    .subtitle {
        text-align: center;
        color: #7f8c8d;
        font-size: 1.1em;
        margin-bottom: 30px;
    }
    .pred-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 20px;
        border-radius: 15px;
        color: white;
        text-align: center;
        margin: 10px 0;
    }
    .pred-label { font-size: 2em; font-weight: 700; }
    .pred-conf { font-size: 1.3em; opacity: 0.9; }
    .stat-card {
        background: #f8f9fa;
        padding: 15px;
        border-radius: 10px;
        text-align: center;
        border-left: 4px solid #3498db;
    }
    .match-correct { color: #2ecc71; font-weight: 700; font-size: 1.2em; }
    .match-wrong { color: #e74c3c; font-weight: 700; font-size: 1.2em; }
</style>
""", unsafe_allow_html=True)

# ── Header ──────────────────────────────────────────────────────────
st.markdown('<div class="main-title">🔬 Wafer Defect Detector</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">CNN-based Semiconductor Wafer Map Classification • 8 Defect Types • 91.7% Accuracy</div>', unsafe_allow_html=True)

# ── Load ────────────────────────────────────────────────────────────
model = load_model()
X_test, y_test, idx_to_label = load_data()
label_names = [idx_to_label[i] for i in range(NUM_CLASSES)]

# ── Sidebar ─────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Controls")

    mode = st.radio("Mode", ["🎯 Pick by Defect Type", "🎲 Random Sample", "🔢 Pick by Index"],
                    index=1)

    if mode == "🎯 Pick by Defect Type":
        defect_type = st.selectbox("Select defect type", label_names)
        target_idx = np.where(y_test == label_names.index(defect_type))[0]
        sample_idx = st.slider("Sample #", 0, len(target_idx)-1, 0)
        chosen_idx = target_idx[sample_idx]

    elif mode == "🎲 Random Sample":
        if st.button("🔄 New Random Sample", use_container_width=True):
            st.session_state["rand_idx"] = np.random.randint(0, len(y_test))
        chosen_idx = st.session_state.get("rand_idx", 42)

    else:
        chosen_idx = st.number_input("Test sample index", 0, len(y_test)-1, 0)

    st.divider()
    st.markdown("### 📊 Model Info")
    st.markdown(f"- **Architecture**: WaferCNN")
    st.markdown(f"- **Parameters**: 110,664")
    st.markdown(f"- **Test Samples**: {len(y_test):,}")
    st.markdown(f"- **Framework**: PyTorch")

# ── Main content ────────────────────────────────────────────────────
wafer_map = X_test[chosen_idx, :, :, 0]
true_label = idx_to_label[y_test[chosen_idx]]

# Run prediction
probs = predict(model, wafer_map)
pred_idx = int(probs.argmax())
pred_label = idx_to_label[pred_idx]
confidence = float(probs[pred_idx])
is_correct = pred_label == true_label

# Layout
col1, col2 = st.columns([1, 1.2])

with col1:
    st.markdown("### 🗺️ Wafer Map")
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(wafer_map, cmap="inferno", interpolation="nearest")
    ax.axis("off")
    ax.set_title(f"Test Sample #{chosen_idx}", fontsize=14, fontweight="bold", pad=10)
    st.pyplot(fig)
    plt.close()

    # True vs Predicted
    match_class = "match-correct" if is_correct else "match-wrong"
    match_icon = "✅" if is_correct else "❌"
    st.markdown(f"""
    <div class="stat-card">
        <strong>True Label:</strong> {true_label} &nbsp;&nbsp;|&nbsp;&nbsp;
        <strong>Predicted:</strong> {pred_label} &nbsp;&nbsp;
        <span class="{match_class}">{match_icon} {'Correct!' if is_correct else 'Incorrect'}</span>
    </div>
    """, unsafe_allow_html=True)

with col2:
    # Prediction box
    st.markdown(f"""
    <div class="pred-box">
        <div class="pred-label">{pred_label}</div>
        <div class="pred-conf">Confidence: {confidence:.1%}</div>
    </div>
    """, unsafe_allow_html=True)

    # Probability bars
    st.markdown("### 📊 Class Probabilities")
    sorted_indices = np.argsort(probs)[::-1]
    for idx in sorted_indices:
        name = idx_to_label[idx]
        prob = probs[idx]
        color = DEFECT_COLORS.get(name, "#95a5a6")
        is_pred = "**" if idx == pred_idx else ""
        st.markdown(f"{is_pred}{name}{is_pred}")
        st.progress(float(prob), text=f"{prob:.1%}")

    # Defect description
    st.markdown("### 💡 What is this defect?")
    st.info(DEFECT_INFO.get(pred_label, "Unknown defect type"))

# ── Footer: Batch Demo ──────────────────────────────────────────────
st.divider()
st.markdown("### 🧪 Batch Demo — 10 Random Predictions")

if st.button("🚀 Run Batch Prediction", use_container_width=True):
    rand_indices = np.random.choice(len(y_test), 10, replace=False)
    cols = st.columns(5)

    correct_count = 0
    for i, idx in enumerate(rand_indices):
        wmap = X_test[idx, :, :, 0]
        p = predict(model, wmap)
        p_idx = int(p.argmax())
        p_label = idx_to_label[p_idx]
        t_label = idx_to_label[y_test[idx]]
        ok = p_label == t_label
        if ok:
            correct_count += 1

        with cols[i % 5]:
            fig2, ax2 = plt.subplots(figsize=(3, 3))
            ax2.imshow(wmap, cmap="inferno", interpolation="nearest")
            ax2.axis("off")
            color = "green" if ok else "red"
            ax2.set_title(f"True: {t_label}\nPred: {p_label}\n{p[p_idx]:.0%}",
                         fontsize=8, color=color, fontweight="bold")
            st.pyplot(fig2)
            plt.close()

    st.success(f"Batch accuracy: {correct_count}/10 ({correct_count*10}%) correct")
