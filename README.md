<div align="center">

# 🚶 Gait-Analysis — TCN & MediaPipe Biomechanical Pose Pipeline

**Markerless Video Pose Extraction, Cubic-Spline Gap Filling, Butterworth Filtering & Temporal Convolutional Network (TCN) Gait Classification**

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-TCN-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-BODY__25-0097A7?style=for-the-badge)](https://developers.google.com/mediapipe)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](LICENSE)

<br>

![Gait Metrics Report](gait_metrics_report.png)

### MediaPipe BODY_25 Pose Trail Visualization

![Pose Trail Visualization](docs/visualizations/pose_trail.gif)

</div>

---

## 🎯 Overview

**Gait-Analysis** is a modular computer-vision and deep-learning pipeline for clinical & biomechanical gait evaluation from standard video. It maps 33 MediaPipe landmarks into `BODY_25` keypoints, smooths trajectories via cubic-spline interpolation and 6 Hz Butterworth low-pass filtering, and classifies temporal gait sequences with a **Temporal Convolutional Network (TCN)**.

---

## 🏗️ Pipeline Architecture

```mermaid
flowchart LR
    VID[Input Video / Camera] --> MP[MediaPipe Pose Manager<br/>33 Landmarks -> BODY_25]
    MP --> PREP[Preprocessing<br/>Cubic Spline + 6Hz Butterworth Filter]
    PREP --> TCN[TCN Gait Model<br/>Dilated Causal 1D Convolutions]
    TCN --> METRICS[Gait Metrics & Visualization Report]
```

---

## 📁 Repository Structure

```text
Gait-Analysis/
├── core/
│   ├── pose_processor_manager.py  # Unified pose backend abstraction
│   ├── mediapipe_integration.py   # MediaPipe -> BODY_25 mapping
│   ├── gait_data_preprocessing.py # Interpolation, Butterworth filtering & features
│   ├── tcn_gait_model.py          # Temporal Convolutional Network architecture
│   └── gait_training.py           # Cross-validation training & evaluation
├── configs/                       # Pipeline & hyperparameter JSON configs
├── scripts/run_gait_analysis.py   # CLI runner with feature toggles
├── usecases/                      # Gait & medical gait analysis workflows
└── docs/                          # Module, installation & TCN documentation
```

---

## 🚀 Quick Start

```bash
pip install -r requirements.txt
python scripts/run_gait_analysis.py --input path/to/walk.mp4 --with-visualization
```
