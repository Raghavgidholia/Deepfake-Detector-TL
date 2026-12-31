import cv2
import numpy as np
from PIL import Image
from src.utils import get_risk_tier


class VideoProcessor:
    """Samples keyframes from videos, runs batch face detection/inference, and generates peak Grad-CAM."""

    def __init__(self, face_extractor, detector, explainer):
        """
        Args:
            face_extractor: Initialized FaceExtractor instance
            detector: Initialized DeepfakeDetector instance
            explainer: Initialized GradCAMExplainer instance
        """
        self.face_extractor = face_extractor
        self.detector = detector
        self.explainer = explainer

    def analyze_video(
        self,
        video_path: str,
        max_frames: int = 16,
        threshold: float = 0.5,
        min_face_confidence: float = 0.70,
    ) -> dict:
        """
        Analyzes a video file across evenly spaced keyframes.

        Args:
            video_path: Path to the uploaded video file
            max_frames: Maximum number of evenly spaced frames to sample
            threshold: Fake decision threshold (default 0.5)
            min_face_confidence: Minimum BlazeFace confidence to filter blurry/side-profile frames

        Returns:
            dict containing overall verdict, aggregated probabilities, per-frame timeline data,
            and Grad-CAM visualization for the most suspicious frame.
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Unable to open video file: {video_path}")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        duration_sec = round(total_frames / fps, 2) if total_frames > 0 else 0.0

        if total_frames <= 0:
            cap.release()
            return {"error": "Video contains zero readable frames."}

        # Select evenly spaced frame indices across the entire video duration
        num_to_sample = min(max_frames, total_frames)
        sample_indices = np.linspace(0, total_frames - 1, num=num_to_sample, dtype=int)

        sampled_records = []
        for frame_idx in sample_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
            ret, bgr_frame = cap.read()
            if not ret or bgr_frame is None:
                continue

            rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
            faces = self.face_extractor.extract_faces(rgb_frame)
            if not faces:
                continue

            # Take primary (largest) face in frame and skip low-confidence/blurry detections
            primary_face = faces[0]
            if primary_face["confidence"] < min_face_confidence:
                continue

            timestamp_sec = round(float(frame_idx) / fps, 2)
            sampled_records.append({
                "frame_idx": int(frame_idx),
                "timestamp_sec": timestamp_sec,
                "rgb_frame": rgb_frame,
                "face_pil": primary_face["face_pil"],
                "bbox": primary_face["bbox"],
                "face_conf": primary_face["confidence"],
            })

        cap.release()

        if not sampled_records:
            return {
                "error": "No clear human faces detected across sampled video frames.",
                "frames_sampled": int(num_to_sample),
                "faces_detected": 0,
            }

        # Run single batched inference across all extracted faces
        face_pils = [rec["face_pil"] for rec in sampled_records]
        predictions = self.detector.predict_batch(face_pils)

        timeline = []
        fake_probs = []
        for rec, pred in zip(sampled_records, predictions):
            fake_probs.append(pred["fake_prob"])
            timeline.append({
                "frame_idx": rec["frame_idx"],
                "timestamp_sec": rec["timestamp_sec"],
                "fake_prob": pred["fake_prob"],
                "real_prob": pred["real_prob"],
                "label": pred["label"],
                "face_pil": rec["face_pil"],
                "rgb_frame": rec["rgb_frame"],
                "bbox": rec["bbox"],
            })

        # Temporal aggregation: median is robust against single-frame blur/compression spikes
        agg_fake_prob = round(float(np.median(fake_probs)), 4)
        agg_real_prob = round(1.0 - agg_fake_prob, 4)

        is_fake = agg_fake_prob >= threshold
        verdict = "AI-Manipulated (Fake)" if is_fake else "Authentic (Real)"
        confidence = agg_fake_prob if is_fake else agg_real_prob
        risk_level = get_risk_tier(agg_fake_prob)

        # Generate Grad-CAM heatmap on the frame with highest fake probability
        peak_entry = max(timeline, key=lambda item: item["fake_prob"])
        gradcam_pil, _ = self.explainer.generate_heatmap(peak_entry["face_pil"])

        annotated_peak_frame = self.face_extractor.draw_bounding_boxes(
            peak_entry["rgb_frame"],
            [{"bbox": peak_entry["bbox"]}],
            label=f"{verdict} ({confidence * 100:.1f}%)",
            is_fake=is_fake,
        )

        return {
            "verdict": verdict,
            "is_fake": is_fake,
            "fake_prob": agg_fake_prob,
            "real_prob": agg_real_prob,
            "confidence": round(confidence, 4),
            "risk_level": risk_level,
            "duration_sec": duration_sec,
            "frames_sampled": int(num_to_sample),
            "faces_analyzed": len(timeline),
            "timeline": timeline,
            "peak_frame": {
                "frame_idx": peak_entry["frame_idx"],
                "timestamp_sec": peak_entry["timestamp_sec"],
                "fake_prob": peak_entry["fake_prob"],
                "face_pil": peak_entry["face_pil"],
                "gradcam_pil": gradcam_pil,
                "annotated_frame": annotated_peak_frame,
            },
        }