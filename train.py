import io
import os
import time
import json
import copy
import random
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms, models
import matplotlib.pyplot as plt


class RandomJPEGCompression:
    """Applies random in-memory JPEG compression to simulate phone/social media photos."""
    def __init__(self, quality_range=(40, 95), p=0.5):
        self.quality_range = quality_range
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() < self.p:
            quality = random.randint(*self.quality_range)
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=quality)
            buf.seek(0)
            return Image.open(buf).convert("RGB")
        return img


def get_dataloaders(data_dir: str, batch_size: int = 32, max_samples_per_class: int | None = None):
    train_transforms = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.80, 1.0), ratio=(0.90, 1.10)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.20, hue=0.05),
        transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5))], p=0.35),
        RandomJPEGCompression(quality_range=(40, 95), p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    val_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_dataset = datasets.ImageFolder(os.path.join(data_dir, "Train"), transform=train_transforms)
    val_dataset = datasets.ImageFolder(os.path.join(data_dir, "Validation"), transform=val_transforms)

    if max_samples_per_class:
        train_dataset = _subsample_balanced(train_dataset, max_samples_per_class)
        val_dataset = _subsample_balanced(val_dataset, max(200, max_samples_per_class // 5))

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    return train_loader, val_loader, train_dataset.dataset.classes if isinstance(train_dataset, Subset) else train_dataset.classes


def _subsample_balanced(dataset: datasets.ImageFolder, per_class: int) -> Subset:
    class_counts = {0: 0, 1: 0}
    selected_indices = []
    for idx, (_, label) in enumerate(dataset.samples):
        if class_counts[label] < per_class:
            selected_indices.append(idx)
            class_counts[label] += 1
        if all(c >= per_class for c in class_counts.values()):
            break
    return Subset(dataset, selected_indices)


def build_model(num_classes: int = 2, freeze_early_layers: bool = True) -> nn.Module:
    weights = models.EfficientNet_B0_Weights.DEFAULT
    model = models.efficientnet_b0(weights=weights)

    if freeze_early_layers:
        for param in model.features[:5].parameters():
            param.requires_grad = False

    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.35, inplace=True),
        nn.Linear(in_features, 256),
        nn.ReLU(inplace=True),
        nn.Dropout(p=0.2),
        nn.Linear(256, num_classes),
    )
    return model


def train_model(
    data_dir: str,
    output_dir: str = "models",
    epochs: int = 4,
    batch_size: int = 32,
    lr: float = 3e-5,
    max_samples: int | None = 5000,
    resume_from: str | None = None,
):
    os.makedirs(output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    print(f"Training on device: {device}")

    train_loader, val_loader, class_names = get_dataloaders(data_dir, batch_size, max_samples)
    print(f"Class mapping: { {name: i for i, name in enumerate(class_names)} }")

    model = build_model(num_classes=len(class_names)).to(device)
    if resume_from and os.path.exists(resume_from):
        checkpoint = torch.load(resume_from, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        print(f"Resumed weights from {resume_from} (prev val_acc: {checkpoint.get('val_acc', 0.0):.4f})")

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

    start_time = time.time()
    for epoch in range(epochs):
        print(f"\nEpoch {epoch + 1}/{epochs}")
        print("-" * 30)

        for phase, loader in [("train", train_loader), ("val", val_loader)]:
            model.train() if phase == "train" else model.eval()
            running_loss, running_corrects, total = 0.0, 0, 0

            for inputs, labels in loader:
                inputs, labels = inputs.to(device), labels.to(device)
                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == "train"):
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)
                    _, preds = torch.max(outputs, 1)

                    if phase == "train":
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data).item()
                total += inputs.size(0)

            if phase == "train":
                scheduler.step()

            epoch_loss = running_loss / total
            epoch_acc = running_corrects / total
            history[f"{phase}_loss"].append(round(epoch_loss, 4))
            history[f"{phase}_acc"].append(round(epoch_acc, 4))
            print(f"{phase.capitalize()} Loss: {epoch_loss:.4f} | Acc: {epoch_acc:.4f}")

            if phase == "val" and epoch_acc > best_acc:
                best_acc = epoch_acc
                best_model_wts = copy.deepcopy(model.state_dict())
                torch.save({
                    "model_state_dict": best_model_wts,
                    "class_names": class_names,
                    "val_acc": best_acc,
                    "architecture": "efficientnet_b0",
                }, os.path.join(output_dir, "best_deepfake_model.pth"))

    elapsed = time.time() - start_time
    print(f"\nTraining complete in {elapsed // 60:.0f}m {elapsed % 60:.0f}s | Best Val Acc: {best_acc:.4f}")

    with open(os.path.join(output_dir, "training_history.json"), "w") as f:
        json.dump(history, f, indent=2)

    _plot_curves(history, os.path.join(output_dir, "training_curves.png"))


def _plot_curves(history: dict, save_path: str):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    epochs_range = range(1, len(history["train_loss"]) + 1)

    ax1.plot(epochs_range, history["train_loss"], label="Train Loss", marker="o")
    ax1.plot(epochs_range, history["val_loss"], label="Val Loss", marker="o")
    ax1.set_title("Loss Curve")
    ax1.set_xlabel("Epoch")
    ax1.legend()

    ax2.plot(epochs_range, history["train_acc"], label="Train Accuracy", marker="o")
    ax2.plot(epochs_range, history["val_acc"], label="Val Accuracy", marker="o")
    ax2.set_title("Accuracy Curve")
    ax2.set_xlabel("Epoch")
    ax2.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune EfficientNet-B0 for Deepfake Detection (v3)")
    parser.add_argument("--data_dir", type=str, default="datasets/Dataset")
    parser.add_argument("--output_dir", type=str, default="models")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--max_samples", type=int, default=5000, help="Max samples per class (set 0 for full dataset)")
    parser.add_argument("--resume_from", type=str, default=None, help="Path to v2 checkpoint to fine-tune from")
    args = parser.parse_args()

    train_model(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        max_samples=args.max_samples if args.max_samples > 0 else None,
        resume_from=args.resume_from,
    )