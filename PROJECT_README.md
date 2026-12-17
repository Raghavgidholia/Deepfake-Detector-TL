# Deepfake Forensic Detector

A modular, explainable deepfake detection system built with **PyTorch**, **EfficientNet-B0 (Transfer Learning)**, **MediaPipe BlazeFace**, **Grad-CAM**, and **Streamlit**. Detects AI-manipulated faces across both **images** and **videos** with visual attention heatmaps and frame-by-frame temporal scoring.

## Key Features
- **Face Extraction (`src/face_extractor.py`):** MediaPipe BlazeFace detection with 25% margin padding, largest-face sorting, and clamped bounding-box labels.
- **Fine-Tuned Classifier (`src/detector.py`):** Transfer learning on EfficientNet-B0 (first 5 blocks frozen, ~4.03M upper parameters fine-tuned) with automatic `CUDA` / `MPS` / `CPU` dispatch, batched inference, and calibrated risk tiers.
- **Visual Explainability (`src/explainability.py`):** Pure PyTorch Grad-CAM targeting `model.features[-1]` to highlight exact facial regions driving each verdict.
- **Video Analysis (`src/video_processor.py`):** Uniform keyframe sampling, batched multi-frame inference, weighted temporal aggregation (`70%` mean + `30%` top-3 peak frames), and peak-frame Grad-CAM.
- **Forensic Web App (`app.py`):** Interactive Streamlit UI featuring **Image Analysis**, **Video Analysis** (timeline chart + peak frame), and **Model Training** tabs.

## Iterative Training Results
Fine-tuned on a balanced subset of Kaggle's `manjilkarki/deepfake-and-real-images` dataset (`Fake` vs. `Real`).

| Experiment | Train Images | Learning Rate | Best Val Accuracy | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **v1 (Baseline)** | 5,000 | `3e-4` | **79.50%** | Overfit rapidly after Epoch 1 |
| **v2 (Tuned — Deployed)** | 10,000 | `8e-5` | **93.60%** | Smooth convergence (+14.1% gain) |

![Training Curves](models/training_curves.png)

## Explainability Sample (Grad-CAM)
![Grad-CAM Example](assets/test_gradcam.jpg)

## Project Structure
```text
Deepfake-Detector-TL/
├── app.py                     # Streamlit forensic web app
├── train.py                   # EfficientNet-B0 transfer learning pipeline
├── requirements.txt           # Deployment dependencies (headless OpenCV)
├── assets/
│   ├── blaze_face_short_range.tflite
│   ├── sample_face.jpg
│   └── test_gradcam.jpg
├── models/
│   ├── best_deepfake_model.pth
│   ├── training_curves.png
│   └── training_history.json
└── src/
    ├── face_extractor.py      # MediaPipe BlazeFace cropping & annotation
    ├── detector.py            # DeepfakeDetector inference engine
    ├── explainability.py      # Grad-CAM heatmap generator
    └── video_processor.py     # Keyframe sampling & temporal aggregation