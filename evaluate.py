import json
import os
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from src.detector import DeepfakeDetector


def evaluate_model(
    data_dir: str = "dataset/Validation",
    weights_path: str = "models/best_deepfake_model.pth",
    output_dir: str = "models",
    batch_size: int = 32,
):
    if not os.path.exists(data_dir):
        raise FileNotFoundError(
            f"Validation directory not found at '{data_dir}'. "
            "Pass your local validation folder path via data_dir."
        )

    os.makedirs(output_dir, exist_ok=True)
    detector = DeepfakeDetector(weights_path=weights_path)
    device = detector.device
    model = detector.model
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    val_dataset = datasets.ImageFolder(root=data_dir, transform=transform)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    class_names = val_dataset.classes  # Expected: ['Fake', 'Real']

    y_true = []
    y_pred = []
    y_fake_probs = []

    print(f"Evaluating on {len(val_dataset)} images from '{data_dir}' using {device}...")
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            preds = torch.argmax(probs, dim=1)

            y_true.extend(labels.numpy().tolist())
            y_pred.extend(preds.cpu().numpy().tolist())
            # Index 0 = Fake, Index 1 = Real (ImageFolder alphabetical order)
            y_fake_probs.extend(probs[:, 0].cpu().numpy().tolist())

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    y_fake_probs = np.array(y_fake_probs)

    # Classification Report
    report_str = classification_report(y_true, y_pred, target_names=class_names, digits=4)
    print("\n=== Classification Report ===")
    print(report_str)

    # ROC-AUC (treat Fake=0 as positive class for binary curve)
    y_true_fake = (y_true == 0).astype(int)
    auc_score = roc_auc_score(y_true_fake, y_fake_probs)
    print(f"ROC-AUC Score (Fake vs. Real): {auc_score:.4f}")

    # Plot 1: Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(cmap="Blues", ax=ax, values_format="d")
    ax.set_title("Validation Confusion Matrix (EfficientNet-B0)")
    cm_path = os.path.join(output_dir, "confusion_matrix.png")
    plt.tight_layout()
    plt.savefig(cm_path, dpi=200)
    plt.close()

    # Plot 2: ROC Curve
    fpr, tpr, _ = roc_curve(y_true_fake, y_fake_probs)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color="#ef4444", lw=2, label=f"ROC Curve (AUC = {auc_score:.4f})")
    plt.plot([0, 1], [0, 1], color="gray", linestyle="--", lw=1)
    plt.xlabel("False Positive Rate (Real flagged as Fake)")
    plt.ylabel("True Positive Rate (Fake caught)")
    plt.title("ROC Curve — Deepfake Detector")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    roc_path = os.path.join(output_dir, "roc_curve.png")
    plt.tight_layout()
    plt.savefig(roc_path, dpi=200)
    plt.close()

    # Save JSON summary
    summary = {
        "samples_evaluated": int(len(val_dataset)),
        "accuracy": float(np.mean(y_true == y_pred)),
        "roc_auc": float(auc_score),
        "confusion_matrix": cm.tolist(),
        "classes": class_names,
    }
    json_path = os.path.join(output_dir, "evaluation_metrics.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved:\n  - {cm_path}\n  - {roc_path}\n  - {json_path}")


if __name__ == "__main__":
    evaluate_model()