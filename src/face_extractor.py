import cv2
import numpy as np
from PIL import Image
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from src.utils import get_risk_tier


class FaceExtractor:
    """Detects and crops faces with configurable margin for deepfake artifact preservation."""

    def __init__(
        self,
        model_path: str = "assets/blaze_face_short_range.tflite",
        min_confidence: float = 0.5,
        margin_ratio: float = 0.25,
    ):
        self.margin_ratio = margin_ratio
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.FaceDetectorOptions(
            base_options=base_options,
            min_detection_confidence=min_confidence,
        )
        self.detector = vision.FaceDetector.create_from_options(options)

    def extract_faces(
        self, rgb_image: np.ndarray, target_size: tuple[int, int] = (224, 224)
    ) -> list[dict]:
        """
        Detects faces in an RGB numpy image (H, W, 3) and returns cropped PIL images.

        Returns:
            List of dicts: [{'face_pil': PIL.Image, 'bbox': (x1, y1, x2, y2), 'confidence': float}]
        """
        if rgb_image is None or rgb_image.size == 0:
            return []

        h, w, _ = rgb_image.shape
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)
        detection_result = self.detector.detect(mp_image)

        extracted = []
        for detection in detection_result.detections:
            bbox = detection.bounding_box
            score = detection.categories[0].score

            # Expand bounding box by margin_ratio to capture jawline/hairline blending seams
            pad_w = int(bbox.width * self.margin_ratio)
            pad_h = int(bbox.height * self.margin_ratio)

            x1 = max(0, bbox.origin_x - pad_w)
            y1 = max(0, bbox.origin_y - pad_h)
            x2 = min(w, bbox.origin_x + bbox.width + pad_w)
            y2 = min(h, bbox.origin_y + bbox.height + pad_h)

            if x2 <= x1 or y2 <= y1:
                continue

            face_crop = rgb_image[y1:y2, x1:x2]
            face_pil = Image.fromarray(face_crop).resize(
                target_size, Image.Resampling.LANCZOS
            )

            extracted.append(
                {
                    "face_pil": face_pil,
                    "bbox": (x1, y1, x2, y2),
                    "confidence": round(float(score), 4),
                }
            )

        # Sort by largest face area first so faces[0] is the primary subject
        extracted.sort(
            key=lambda item: (item["bbox"][2] - item["bbox"][0])
            * (item["bbox"][3] - item["bbox"][1]),
            reverse=True,
        )
        return extracted

    def draw_bounding_boxes(
        self,
        rgb_image: np.ndarray,
        detections: list[dict],
        label: str = "",
        is_fake: bool = False,
    ) -> np.ndarray:
        annotated = rgb_image.copy()
        color = (239, 68, 68) if is_fake else (34, 197, 94)

        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)
            if label:
                font = cv2.FONT_HERSHEY_SIMPLEX
                scale = 0.6
                thickness = 2
                (tw, th), baseline = cv2.getTextSize(label, font, scale, thickness)
                # Keep label horizontally inside image bounds
                tx = min(max(0, x1), max(0, annotated.shape[1] - tw - 8))
                ty = max(th + 8, y1 - 8)
                # Solid background pill for crisp contrast
                cv2.rectangle(
                    annotated, (tx, ty - th - 6), (tx + tw + 8, ty + baseline), color, -1
                )
                cv2.putText(
                    annotated, label, (tx + 4, ty - 2), font, scale, (255, 255, 255), thickness
                )
        return annotated