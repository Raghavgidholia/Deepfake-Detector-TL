import json
import os
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms


def build_model(weights_path: str, device: torch.device) -> nn.Module:
    model = models.efficientnet_b0(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.2),
        nn.Linear(in_features, 256),
        nn.ReLU(),
        nn.Dropout(p=0.2),
        nn.Linear(256, 2),
    )
    checkpoint = torch.load(weights_path, map_location=device)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state_dict)
    return model.to(device).eval()


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """Optimize a single scalar temperature T to minimize NLL (cross-entropy)."""
    temperature = nn.Parameter(torch.ones(1, device=logits.device))
    optimizer = torch.optim.LBFGS([temperature], lr=0.01, max_iter=50)
    criterion = nn.CrossEntropyLoss()

    def closure():
        optimizer.zero_grad()
        loss = criterion(logits / temperature.clamp(min=0.05), labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(temperature.clamp(min=0.05).item())


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> tuple:
    """Compute Expected Calibration Error (ECE) and bin statistics."""
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == labels).astype(float)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bin_accs, bin_confs = [], []

    for i in range(n_bins):
        mask = (confidences > bins[i]) & (confidences <= bins[i + 1])
        if np.any(mask):
            acc = np.mean(accuracies[mask])
            conf = np.mean(confidences[mask])
            ece += np.abs(acc - conf) * np.mean(mask)
            bin_accs.append(acc)
            bin_confs.append(conf)

    return float(ece), np.array(bin_confs), np.array(bin_accs)


def evaluate_model(
    data_dir: str = "Dataset/Validation",
    weights_path: str = "models/best_deepfake_model.pth",
    output_dir: str = "models",
    batch_size: int = 64,
):
    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"Validation directory not found at '{data_dir}'.")

    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(weights_path, device)

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    val_dataset = datasets.ImageFolder(root=data_dir, transform=transform)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    class_names = val_dataset.classes  # ['Fake', 'Real']

    all_logits, all_labels = [], []
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            all_logits.append(model(images).cpu())
            all_labels.append(labels)

    logits_tensor = torch.cat(all_logits, dim=0)
    labels_tensor = torch.cat(all_labels, dim=0)

    # Raw softmax probabilities
    raw_probs = F.softmax(logits_tensor, dim=1).numpy()
    y_true = labels_tensor.numpy()
    y_pred = np.argmax(raw_probs, axis=1)
    y_fake_probs = raw_probs[:, 0]

    # Temperature Scaling
    temp = fit_temperature(logits_tensor.to(device), labels_tensor.to(device))
    cal_probs = F.softmax(logits_tensor / temp, dim=1).numpy()
    ece_raw, conf_raw, acc_raw = compute_ece(raw_probs, y_true)
    ece_cal, conf_cal, acc_cal = compute_ece(cal_probs, y_true)

    print(f"\nTemperature T = {temp:.4f} | Raw ECE = {ece_raw:.4f} -> Calibrated ECE = {ece_cal:.4f}")
    print("\n=== Classification Report ===")
    print(classification_report(y_true, y_pred, target_names=class_names, digits=4))

    y_true_fake = (y_true == 0).astype(int)
    auc_score = roc_auc_score(y_true_fake, y_fake_probs)
    print(f"ROC-AUC Score (Fake vs. Real): {auc_score:.4f}")

    # 1. Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names).plot(
        cmap="Blues", ax=ax, values_format="d"
    )
    ax.set_title("Validation Confusion Matrix (EfficientNet-B0)")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "confusion_matrix.png"), dpi=200)
    plt.close()

    # 2. ROC Curve
    fpr, tpr, _ = roc_curve(y_true_fake, y_fake_probs)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color="#ef4444", lw=2, label=f"ROC Curve (AUC = {auc_score:.4f})")
    plt.plot([0, 1], [0, 1], color="gray", linestyle="--", lw=1)
    plt.xlabel("False Positive Rate (Real flagged as Fake)")
    plt.ylabel("True Positive Rate (Fake caught)")
    plt.title("ROC Curve — Deepfake Detector")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "roc_curve.png"), dpi=200)
    plt.close()

    # 3. Reliability Diagram (Before vs After Calibration)
    plt.figure(figsize=(6, 5))
    plt.plot([0, 1], [0, 1], "k--", label="Perfectly Calibrated")
    plt.plot(conf_raw, acc_raw, "o-", color="#ef4444", label=f"Raw Softmax (ECE={ece_raw:.3f})")
    plt.plot(conf_cal, acc_cal, "s-", color="#22c55e", label=f"Temp Scaled T={temp:.2f} (ECE={ece_cal:.3f})")
    plt.xlabel("Mean Predicted Confidence")
    plt.ylabel("Actual Accuracy")
    plt.title("Reliability Diagram — Probability Calibration")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "reliability_diagram.png"), dpi=200)
    plt.close()

    # Save metrics JSON
    summary = {
        "samples_evaluated": int(len(val_dataset)),
        "accuracy": float(np.mean(y_true == y_pred)),
        "roc_auc": float(auc_score),
        "temperature": float(temp),
        "ece_raw": float(ece_raw),
        "ece_calibrated": float(ece_cal),
        "confusion_matrix": cm.tolist(),
        "classes": class_names,
    }
    with open(os.path.join(output_dir, "evaluation_metrics.json"), "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    evaluate_model()