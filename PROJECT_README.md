# Deepfake Forensic Detector

A production-grade web application for detecting AI-manipulated faces in **portrait images, group photos, and video clips**, built with **PyTorch**, **EfficientNet-B0**, **MediaPipe BlazeFace**, **Grad-CAM**, and **Streamlit**.

## Key Features
- **Single & Multi-Face Batch Detection:** Automatically detects multiple faces in group photos with MediaPipe BlazeFace (25% margin) and runs batched inference with numbered bounding boxes (`#1`, `#2`, ...).
- **Adjustable Sensitivity Slider:** Real-time **Fake Decision Threshold** slider (`0.10` – `0.90`) in the sidebar to balance recall vs. false positives on real-world photos.
- **Grad-CAM Visual Explainability:** Highlights the facial regions (eyes, mouth, jawline, textures) that contributed most strongly to each prediction.
- **No-Face Guardrail:** Gracefully warns users when no human face is detected instead of crashing.
- **Video Forensic Analysis:** Samples keyframes, tracks frame-by-frame fake probability on a timeline chart, and surfaces the peak suspicious frame with Grad-CAM.
- **Auto-Downloading Weights:** Model weights (`best_deepfake_model.pth`) are hosted via GitHub Releases and fetched automatically on startup via `ensure_model_weights()`.

## Iterative Model Performance
Fine-tuned on a balanced subset of `manjilkarki/deepfake-and-real-images` (`10,000` training images across `Fake` and `Real` classes).

| Experiment | Train Samples | Learning Rate | Best Val Accuracy | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **v1 (Baseline)** | 5,000 | `3e-4` | **79.50%** | Overfit rapidly after Epoch 1 |
| **v2 (Tuned)** | 10,000 | `8e-5` | **93.60%** | Smooth convergence, +14.1% gain |
| **v3 (Robust — Deployed)** | 10,000 | `3e-5` | **94.05%** | Fine-tuned from v2 with random JPEG compression, Gaussian blur, color jitter & random crop; reduced smartphone false positives |

### Full Validation Set Evaluation (39,428 images — v2 Baseline Calibration)
- **Overall Validation Accuracy:** `90.80%`
- **Probability Calibration (Temperature Scaling):** Optimal $T = 0.9960$ (ECE `0.0172` → `0.0171`)
- Artifacts saved in `models/`: `confusion_matrix.png`, `roc_curve.png`, `reliability_diagram.png`, `evaluation_metrics.json`, `training_curves.png`.

## Local Setup & Usage
```bash
git clone [https://github.com/](https://github.com/)<your-username>/Deepfake-Detector-TL.git
cd Deepfake-Detector-TL
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python -m streamlit run app.py