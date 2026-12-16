import os
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms, models


class DeepfakeDetector:
    """Runs inference using the fine-tuned EfficientNet-B0 deepfake classifier."""

    def __init__(self, weights_path: str = "models/best_deepfake_model.pth"):
        if not os.path.exists(weights_path):
            raise FileNotFoundError(
                f"Model weights not found at '{weights_path}'. Ensure Day 3 weights are saved in models/."
            )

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

    def predict_face(self, face_pil: Image.Image) -> dict:
        """
        Runs inference on a single cropped PIL face image.

        Returns:
            dict with keys: label, fake_prob, real_prob, confidence, risk_level, is_fake
        """
        if face_pil.mode != "RGB":
            face_pil = face_pil.convert("RGB")

        input_tensor = self.transform(face_pil).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.model(input_tensor)
            probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

        fake_prob = float(probs[self.fake_idx])
        real_prob = float(probs[self.real_idx])
        is_fake = fake_prob >= 0.5
        label = "AI-Manipulated (Fake)" if is_fake else "Authentic (Real)"
        confidence = fake_prob if is_fake else real_prob

        if fake_prob >= 0.75:
            risk_level = "High Risk — Strong Manipulation Signals"
        elif fake_prob >= 0.45:
            risk_level = "Uncertain / Borderline — Manual Review Advised"
        else:
            risk_level = "Low Risk — Consistent with Authentic Media"

        return {
            "label": label,
            "is_fake": is_fake,
            "fake_prob": round(fake_prob, 4),
            "real_prob": round(real_prob, 4),
            "confidence": round(confidence, 4),
            "risk_level": risk_level,
        }

    def predict_batch(self, face_pils: list[Image.Image]) -> list[dict]:
        """Batch inference for multiple faces or sampled video frames (much faster than a loop)."""
        if not face_pils:
            return []

        tensors = torch.stack([
            self.transform(img.convert("RGB")) for img in face_pils
        ]).to(self.device)

        with torch.no_grad():
            logits = self.model(tensors)
            probs = torch.softmax(logits, dim=-1).cpu().numpy()

        results = []
        for prob_vec in probs:
            fake_prob = float(prob_vec[self.fake_idx])
            real_prob = float(prob_vec[self.real_idx])
            is_fake = fake_prob >= 0.5
            confidence = fake_prob if is_fake else real_prob

            if fake_prob >= 0.75:
                risk_level = "High Risk — Strong Manipulation Signals"
            elif fake_prob >= 0.45:
                risk_level = "Uncertain / Borderline — Manual Review Advised"
            else:
                risk_level = "Low Risk — Consistent with Authentic Media"

            results.append({
                "label": "AI-Manipulated (Fake)" if is_fake else "Authentic (Real)",
                "is_fake": is_fake,
                "fake_prob": round(fake_prob, 4),
                "real_prob": round(real_prob, 4),
                "confidence": round(confidence, 4),
                "risk_level": risk_level,
            })
        return results