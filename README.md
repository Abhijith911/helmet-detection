# ⛑️ AI-Based Helmet Detection System

<p align="center">
  <img src="https://img.shields.io/badge/Model-YOLO11s-green?style=for-the-badge&logo=python"/>
  <img src="https://img.shields.io/badge/mAP@50-86.9%25-brightgreen?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/Classes-2-blue?style=for-the-badge"/>
  <img src="https://img.shields.io/badge/Framework-PyTorch-red?style=for-the-badge&logo=pytorch"/>
  <img src="https://img.shields.io/badge/UI-Gradio-orange?style=for-the-badge"/>
</p>

<p align="center">
  A real-time motorcycle helmet detection system built using <strong>YOLO11s</strong> object detection.<br/>
  Detects whether motorcycle riders are wearing helmets or not from images and live video feeds.
</p>

<p align="center">
  <strong>Saintgits College of Engineering — IEEE Student Branch</strong>
</p>

---

## 🎯 Overview

This project implements an AI-powered helmet detection system that classifies motorcycle riders into two categories:

| Class | Description |
|---|---|
| ✅ `With Helmet` | Rider is wearing a helmet |
| 🚨 `Without Helmet` | Rider is not wearing a helmet |

---

## 📊 Model Performance

| Metric | With Helmet | Without Helmet | Overall |
|---|---|---|---|
| Precision | 0.855 | 0.832 | 0.843 |
| Recall | 0.897 | 0.730 | 0.814 |
| **mAP@50** | **0.922** | **0.815** | **0.869** |
| mAP@50-95 | 0.494 | 0.376 | 0.435 |

- **Model:** YOLO11s
- **Training Time:** ~53 minutes
- **Inference Speed:** 5.2ms per image
- **Model Size:** 19.2MB

---

## 📁 Dataset

| Property | Details |
|---|---|
| Dataset | Bike Helmet Detection |
| Source | Roboflow Universe |
| Total Images | 3,735 |
| Training Set | 3,546 (95%) |
| Validation Set | ~110 (3%) |
| Test Set | ~79 (2%) |
| Classes | With Helmet, Without Helmet |

---

## 🚀 Quick Start (Testing Only)

### 1. Clone the repository
```bash
git clone https://github.com/Abhijith911/helmet-detection.git
cd helmet-detection
```

### 2. Install dependencies
```bash
pip install ultralytics gradio pillow opencv-python
```

### 3. Run the interactive UI
```bash
python app.py
```
Open your browser at **http://localhost:7860** and drag & drop any motorcycle image!

---

## 🖥️ Usage

### Interactive UI (Recommended for demo)
```bash
python app.py
```
- Drag & drop images from browser or file explorer
- Adjustable confidence threshold slider
- Real-time detection with bounding boxes

### Test on dataset images
```bash
python test.py
```
- Loops through test images one by one
- Press **Enter** for next image
- Press **Ctrl+C** to quit

---

## 📂 Project Structure

```
helmet-detection/
├── best.pt              # Trained YOLO11s model weights (19.2MB)
├── app.py               # Gradio interactive UI
├── test.py              # Image-by-image test viewer
├── train.py             # Training script (Round 1)
├── train2.py            # Training script (Round 2 - fine-tuning)
├── remap.py             # Label remapping script for dataset 2
└── data.yaml            # Dataset configuration
```

---

## ⚙️ System Requirements

| Component | Minimum | Recommended |
|---|---|---|
| Python | 3.9+ | 3.11 |
| RAM | 8GB | 16GB |
| GPU | Optional | NVIDIA RTX (CUDA) |
| Storage | 500MB | 2GB |

> ✅ Works on CPU too — no GPU required for inference!

---

## 🏋️ Training (Optional)

If you want to retrain the model yourself:

```bash
# Install dependencies
pip install ultralytics roboflow

# Run training
python train.py
```

Training config:
- **Epochs:** 50
- **Batch size:** 16
- **Image size:** 640×640
- **Optimizer:** AdamW
- **Precision:** FP16

---

## 🛠️ Built With

- [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics)
- [PyTorch](https://pytorch.org/)
- [Gradio](https://gradio.app/)
- [Roboflow](https://roboflow.com/)
- [OpenCV](https://opencv.org/)

---

