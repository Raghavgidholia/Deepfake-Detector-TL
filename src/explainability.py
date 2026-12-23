import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from src.utils import get_risk_tier


class GradCAMExplainer:
    """Generates Grad-CAM visual attention heatmaps for EfficientNet-B0 predictions."""

    def __init__(self, detector):
        """
        Args:
            detector: An initialized DeepfakeDetector instance from src/detector.py
        """
        self.detector = detector
        self.model = detector.model
        self.device = detector.device
        self.transform = detector.transform

        # Target the final convolutional block of EfficientNet-B0 (7x7 spatial resolution)
        self.target_layer = self.model.features[-1]
        self.activations = None
        self.gradients = None

        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def generate_heatmap(
        self,
        face_pil: Image.Image,
        target_class_idx: int | None = None,
        alpha: float = 0.45,
    ) -> tuple[Image.Image, np.ndarray]:
        """
        Computes Grad-CAM heatmap overlay for a cropped 224x224 PIL face image.

        Args:
            face_pil: Cropped RGB face PIL image.
            target_class_idx: Class index to explain (None = explain predicted class).
            alpha: Heatmap blend opacity (0.0 to 1.0).

        Returns:
            (overlay_pil, raw_cam_2d): Blended PIL visualization and normalized [0, 1] heatmap array.
        """
        rgb_pil = face_pil.convert("RGB").resize((224, 224), Image.Resampling.LANCZOS)
        input_tensor = self.transform(rgb_pil).unsqueeze(0).to(self.device)
        input_tensor.requires_grad_(True)

        self.model.eval()
        self.model.zero_grad()

        # Forward pass triggers forward_hook
        logits = self.model(input_tensor)
        if target_class_idx is None:
            target_class_idx = int(torch.argmax(logits, dim=-1).item())

        # Backward pass on target class logit triggers backward_hook
        score = logits[0, target_class_idx]
        score.backward()

        # Global average pooling of gradients across spatial dimensions (H, W) -> (C,)
        weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
        cam = torch.sum(weights * self.activations, dim=1).squeeze(0)   # (7, 7)
        cam = F.relu(cam)

        # Normalize to [0, 1]
        cam_np = cam.cpu().numpy()
        if cam_np.max() > 0:
            cam_np = (cam_np - cam_np.min()) / (cam_np.max() - cam_np.min())

        # Upsample 7x7 map to 224x224 and apply JET colormap
        cam_resized = cv2.resize(cam_np, (224, 224), interpolation=cv2.INTER_CUBIC)
        heatmap_bgr = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
        heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

        # Blend original face with thermal heatmap
        face_np = np.array(rgb_pil, dtype=np.float32)
        blended = (1.0 - alpha) * face_np + alpha * heatmap_rgb.astype(np.float32)
        blended_uint8 = np.clip(blended, 0, 255).astype(np.uint8)

        return Image.fromarray(blended_uint8), cam_resized