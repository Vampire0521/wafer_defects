# 🔬 Wafer Defect Detection using CNN

A deep learning pipeline for classifying semiconductor wafer map defects into **8 defect types** using a custom CNN built with PyTorch.

![Wafer Samples](wafer_samples.png)

## 📊 Results

| Metric | Value |
|--------|-------|
| **Overall Accuracy** | **91.7%** |
| **Architecture** | Custom WaferCNN (3-block CNN) |
| **Parameters** | 110,664 |
| **Framework** | PyTorch |
| **Test Samples** | 5,104 |

### Per-Class Performance

| Defect Type | Precision | Recall | F1-Score |
|-------------|-----------|--------|----------|
| Center | 0.912 | 0.913 | 0.912 |
| Donut | 0.785 | 0.856 | 0.819 |
| Edge-Loc | 0.894 | 0.923 | 0.908 |
| Edge-Ring | 0.986 | 0.977 | 0.982 |
| Loc | 0.824 | 0.768 | 0.795 |
| Near-full | 0.784 | 0.967 | 0.866 |
| Random | 0.857 | 0.902 | 0.879 |
| Scratch | 0.874 | 0.903 | 0.888 |

## 🗂️ Project Structure

```
project_wafer/
├── step1_inspection.py       # Data inspection & overview
├── step2_eda.py              # Exploratory data analysis
├── step3_preprocessing.py    # Image preprocessing (resize to 64x64)
├── step4_split_balance.py    # Train/val/test split & class balancing
├── step5_model.py            # CNN architecture definition
├── step6_train_colab.py      # Training script (designed for Colab GPU)
├── step7_evaluate.py         # Model evaluation & metrics
├── step8_inference.py        # Single-image inference pipeline
├── step9_ensemble_train.py   # Ensemble model training
├── demo_app.py               # 🎯 Streamlit interactive demo
├── best_model.pth            # Trained model weights
├── label_map.json            # Class label mapping
├── class_weights.json        # Class weights for imbalanced data
├── requirements.txt          # Python dependencies
└── *.png                     # EDA & evaluation visualizations
```

## 🚀 Quick Start

### 1. Clone the repo
```bash
git clone https://github.com/Vampire0521/wafer_defects.git
cd wafer_defects
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the Streamlit demo
```bash
streamlit run demo_app.py
```

## 🏗️ Model Architecture

```
WaferCNN(
  Conv2d(1→32, 3×3) → BatchNorm → ReLU → MaxPool(2)
  Conv2d(32→64, 3×3) → BatchNorm → ReLU → MaxPool(2)
  Conv2d(64→128, 3×3) → BatchNorm → ReLU → MaxPool(2)
  AdaptiveAvgPool → Dense(128) → ReLU → Dropout(0.5) → Dense(8)
)
```

## 📈 Training Curves

![Training Curves](training_curves.png)

## 🔍 Evaluation

![Confusion Matrix](confusion_matrix.png)
![Per-Class Accuracy](per_class_accuracy.png)

## 📊 Dataset

- **Source**: [WM-811K Wafer Map Dataset](https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map)
- **Samples**: 25,519 labeled wafer maps
- **Classes**: 8 defect types (Center, Donut, Edge-Loc, Edge-Ring, Loc, Near-full, Random, Scratch)
- **Input Size**: 64×64 grayscale images

## 🛠️ Tech Stack

- **PyTorch** — Deep learning framework
- **Streamlit** — Interactive web demo
- **scikit-learn** — Metrics & evaluation
- **scikit-image** — Image preprocessing
- **matplotlib** — Visualization

## 📝 Pipeline Steps

1. **Inspection** (`step1`) — Load & inspect raw WM-811K pickle data
2. **EDA** (`step2`) — Visualize class distribution, wafer dimensions, sample maps
3. **Preprocessing** (`step3`) — Resize wafer maps to 64×64, normalize
4. **Split & Balance** (`step4`) — 70/15/15 split with class-weight balancing
5. **Model** (`step5`) — Define lightweight WaferCNN architecture
6. **Training** (`step6`) — Train on GPU with weighted cross-entropy loss
7. **Evaluation** (`step7`) — Generate confusion matrix, classification report
8. **Inference** (`step8`) — Single-sample prediction with visualization
9. **Ensemble** (`step9`) — Train ResNet18/34 + EfficientNet ensemble

## 📄 License

MIT License

## 👤 Author

[Vampire0521](https://github.com/Vampire0521)
