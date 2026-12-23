import os
import urllib.request
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms, models
from src.utils import get_risk_tier

TEMPERATURE = 0.9960  # Fitted on full 39,428-image validation set (ECE: 0.0171)

MODEL_URL = (
    "https://github.com/Raghavgidholia/Deepfake-Detector-TL/"
    "releases/download/v1.0/best_deepfake_model.pth"
)


def ensure_model_weights(weights_path: str = "models/best_deepfake_model.pth") -> None:
    """Download model weights from GitHub Releases if not present locally."""
    if os.path.exists(weights_path):
        return

    parent_dir = os.path.dirname(weights_path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)

    print(f"Downloading model weights to '{weights_path}'...")
    urllib.request.urlretrieve(MODEL_URL, weights_path)
    print("Download complete.")


class DeepfakeDetector:
    """Runs calibrated inference using the fine-tuned EfficientNet-B0 deepfake classifier."""

    def __init__(self, weights_path: str = "models/best_deepfake_model.pth"):
        ensure_model_weights(weights_path)

        self.device = torch.device(
            "cuda"
            if torch.cuda.is_available()
            else ("mps" if torch.backends.mps.is_available() else "cpu")
        )

        # Load checkpoint metadata & weights safely across CPU/MPS/CUDA
        checkpoint = torch.load(weights_path, map_location=self.device, weights_only=True)
        self.class_names = checkpoint.get("class_names", ["Fake", "Real"])
        self.val_acc = checkpoint.get("val_acc", None)

        # Build matching architecture (no need to re-download ImageNet weights since we load state_dict)
        self.model = self._build_architecture(num_classes=len(self.class_names))
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()

        # Identical preprocessing to validation pipeline in train.py
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        # Resolve index positions dynamically from saved class_names
        self.fake_idx = self.class_names.index("Fake")
        self.real_idx = self.class_names.index("Real")

    @staticmethod
    def _build_architecture(num_classes: int = 2) -> nn.Module:
        model = models.efficientnet_b0(weights=None)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.35, inplace=True),
            nn.Linear(in_features, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(256, num_classes),
        )
        return model

    def predict_face(self, face_pil: Image.Image, threshold: float = 0.50) -> dict:
        """
        Runs calibrated inference on a single cropped PIL face image.

        Returns:
            dict with keys: label, is_fake, fake_prob, real_prob, confidence, risk_level
        """
        if face_pil.mode != "RGB":
            face_pil = face_pil.convert("RGB")

        input_tensor = self.transform(face_pil).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.model(input_tensor)
            probs = torch.softmax(logits / TEMPERATURE, dim=-1).squeeze(0).cpu().numpy()

        fake_prob = float(probs[self.fake_idx])
        real_prob = float(probs[self.real_idx])
        is_fake = fake_prob >= threshold
        label = "AI-Manipulated (Fake)" if is_fake else "Authentic (Real)"
        confidence = fake_prob if is_fake else real_prob

        tier = get_risk_tier(fake_prob, threshold=threshold)

        return {
            "label": label,
            "is_fake": is_fake,
            "fake_prob": round(fake_prob, 4),
            "real_prob": round(real_prob, 4),
            "confidence": round(confidence, 4),
            "risk_level": tier["label"],
        }

    def predict_batch(self, face_pils: list[Image.Image], threshold: float = 0.50) -> list[dict]:
        """Calibrated batch inference for multiple faces or sampled video frames."""
        if not face_pils:
            return []

        tensors = torch.stack([
            self.transform(img.convert("RGB")) for img in face_pils
        ]).to(self.device)

        with torch.no_grad():
            logits = self.model(tensors)
            probs = torch.softmax(logits / TEMPERATURE, dim=-1).cpu().numpy()

        results = []
        for prob_vec in probs:
            fake_prob = float(prob_vec[self.fake_idx])
            real_prob = float(prob_vec[self.real_idx])
            is_fake = fake_prob >= threshold
            confidence = fake_prob if is_fake else real_prob

            tier = get_risk_tier(fake_prob, threshold=threshold)

            results.append({
                "label": "AI-Manipulated (Fake)" if is_fake else "Authentic (Real)",
                "is_fake": is_fake,
                "fake_prob": round(fake_prob, 4),
                "real_prob": round(real_prob, 4),
                "confidence": round(confidence, 4),
                "risk_level": tier["label"],
            })
        return results