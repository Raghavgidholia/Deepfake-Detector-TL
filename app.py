import os
import json
import tempfile
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from src.utils import get_risk_tier
from src.face_extractor import FaceExtractor
from src.detector import DeepfakeDetector
from src.explainability import GradCAMExplainer
from src.video_processor import VideoProcessor

st.set_page_config(
    page_title="Deepfake Forensic Detector",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .verdict-box {
        padding: 1rem 1.25rem;
        border-radius: 0.75rem;
        margin-bottom: 1rem;
        border-left: 6px solid;
    }
    .verdict-fake {
        background-color: rgba(239, 68, 68, 0.12);
        border-color: #ef4444;
    }
    .verdict-real {
        background-color: rgba(34, 197, 94, 0.12);
        border-color: #22c55e;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading fine-tuned EfficientNet-B0 & MediaPipe models...")
def load_pipeline():
    extractor = FaceExtractor(
        model_path="assets/blaze_face_short_range.tflite",
        min_confidence=0.5,
        margin_ratio=0.25,
    )
    detector = DeepfakeDetector(weights_path="models/best_deepfake_model.pth")
    explainer = GradCAMExplainer(detector)
    video_processor = VideoProcessor(extractor, detector, explainer)
    return extractor, detector, explainer, video_processor


extractor, detector, explainer, video_processor = load_pipeline()

with st.sidebar:
    st.title("🔍 Facial Controls")
    st.markdown("---")
    st.subheader("Model Details")
    st.markdown(
        f"""
- **Architecture:** EfficientNet-B0 (Transfer Learning)
- **Validation Acc:** `{detector.val_acc * 100:.2f}%`
- **Compute Device:** `{str(detector.device).upper()}`
- **Face Detector:** MediaPipe BlazeFace (25% margin)
        """
    )
    st.markdown("---")
    heatmap_alpha = st.slider(
        "Grad-CAM Overlay Opacity",
        min_value=0.1,
        max_value=0.85,
        value=0.45,
        step=0.05,
        help="Adjust how strongly the attention heatmap blends over the face.",
    )
    max_video_frames = st.slider(
        "Video Keyframes to Sample",
        min_value=4,
        max_value=32,
        value=16,
        step=4,
        help="More frames increase temporal coverage but take slightly longer.",
    )
    st.markdown("---")
    st.markdown("### 🎚️ Detection Sensitivity")
    decision_threshold = st.slider(
        "Fake Decision Threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.50,
        step=0.05,
        help="Lower catches more fakes; higher reduces false positives.",
    )
    st.caption(
        f"Current cutoff: **{decision_threshold:.2f}** · "
        "Lower catches more fakes; higher reduces false positives."
    )
    st.markdown("---")
    st.caption("Built with PyTorch, torchvision, MediaPipe, OpenCV & Streamlit.")

st.title("Deepfake Face Detector")
st.write(
    "Upload a **portrait image**, **group photo**, or **video clip** to detect AI-manipulated faces "
    "using a fine-tuned **EfficientNet-B0** classifier with **Grad-CAM visual explainability**."
)

tab_image, tab_video, tab_metrics = st.tabs(
    ["🖼️ Image Analysis", "🎬 Video Analysis", "📊 Model Training"]
)

with tab_image:
    uploaded_img = st.file_uploader(
        "Upload an image (JPG, JPEG, PNG)",
        type=["jpg", "jpeg", "png"],
        key="image_uploader",
    )

    if uploaded_img is not None:
        pil_image = Image.open(uploaded_img).convert("RGB")
        rgb_array = np.array(pil_image)

        with st.spinner("Detecting face(s) and running forensic analysis..."):
            faces = extractor.extract_faces(rgb_array)

        if not faces:
            st.warning(
                "**No human face detected in this image.**\n\n"
                "Please upload a clearer, front-facing photo with good lighting and minimal occlusion."
            )
            st.image(pil_image, caption="Uploaded Image", use_container_width=True)
        else:
            face_pils = [f["face_pil"] for f in faces]
            results = detector.predict_batch(face_pils, threshold=decision_threshold)

            annotated_img = rgb_array.copy()
            for idx, (face, res) in enumerate(zip(faces, results), start=1):
                short_label = (
                    f"#{idx} {'FAKE' if res['is_fake'] else 'REAL'} "
                    f"({res['confidence'] * 100:.1f}%)"
                )
                annotated_img = extractor.draw_bounding_boxes(
                    annotated_img,
                    [face],
                    label=short_label,
                    is_fake=res["is_fake"],
                )

            num_faces = len(faces)
            fake_count = sum(1 for r in results if r["is_fake"])
            any_fake = fake_count > 0

            css_class = "verdict-fake" if any_fake else "verdict-real"
            if num_faces == 1:
                primary_res = results[0]
                banner_title = f"Verdict: {primary_res['label']}"
                banner_sub = f"<strong>Risk Tier:</strong> {primary_res['risk_level']}"
            else:
                banner_title = (
                    f"Group Photo Summary: {fake_count} of {num_faces} "
                    f"face{'s' if num_faces != 1 else ''} flagged as AI-Manipulated"
                )
                max_fake_prob = max(r["fake_prob"] for r in results)
                overall_tier = get_risk_tier(max_fake_prob, threshold=decision_threshold)
                banner_sub = (
                    f"<strong>Highest Risk Face:</strong> {overall_tier['label']} "
                    f"(Threshold: <code>{decision_threshold:.2f}</code>)"
                )

            st.markdown(
                f"""
                <div class="verdict-box {css_class}">
                    <h3 style="margin:0;">{banner_title}</h3>
                    <p style="margin:0.25rem 0 0 0;">{banner_sub}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.image(
                annotated_img,
                caption=f"Detected {num_faces} Face{'s' if num_faces != 1 else ''} (Bounding Boxes)",
                use_container_width=True,
            )

            st.markdown("### Visual Forensic Breakdown")
            for idx, (face, result) in enumerate(zip(faces, results), start=1):
                gradcam_pil, _ = explainer.generate_heatmap(
                    face["face_pil"], alpha=heatmap_alpha
                )
                status_tag = "FAKE" if result["is_fake"] else "REAL"
                header = (
                    f"Face #{idx} — {status_tag} "
                    f"({result['fake_prob'] * 100:.1f}% Fake Prob · {result['risk_level']})"
                )

                with st.expander(header, expanded=(num_faces == 1 or result["is_fake"] or idx == 1)):
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Fake Probability", f"{result['fake_prob'] * 100:.2f}%")
                    m2.metric("Real Probability", f"{result['real_prob'] * 100:.2f}%")
                    m3.metric("Face Detection Conf.", f"{face['confidence'] * 100:.1f}%")

                    st.progress(
                        result["fake_prob"],
                        text="Manipulation Likelihood Scale (0% Real → 100% Fake)",
                    )

                    c1, c2 = st.columns(2)
                    with c1:
                        st.image(
                            face["face_pil"],
                            caption=f"Face #{idx} Aligned Crop (224×224)",
                            use_container_width=True,
                        )
                    with c2:
                        st.image(
                            gradcam_pil,
                            caption=f"Face #{idx} Grad-CAM Attention Heatmap",
                            use_container_width=True,
                        )

            st.info(
                "**How to read Grad-CAM:** Warmer colors (red/yellow) highlight the facial regions "
                "that contributed most strongly to the prediction."
            )

with tab_video:
    uploaded_vid = st.file_uploader(
        "Upload a video clip (MP4, MOV, AVI)",
        type=["mp4", "mov", "avi"],
        key="video_uploader",
    )

    if uploaded_vid is not None:
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_vid.name)[1])
        tfile.write(uploaded_vid.read())
        tfile.close()

        st.video(tfile.name)

        if st.button("🚀 Analyze Video", type="primary"):
            with st.spinner(f"Sampling {max_video_frames} keyframes and running batch inference..."):
                res = video_processor.analyze_video(tfile.name, max_frames=max_video_frames)

            if "error" in res:
                st.error(res["error"])
            else:
                css_class = "verdict-fake" if res["is_fake"] else "verdict-real"
                st.markdown(
                    f"""
                    <div class="verdict-box {css_class}">
                        <h3 style="margin:0;">Video Verdict: {res['verdict']}</h3>
                        <p style="margin:0.25rem 0 0 0;"><strong>Risk Tier:</strong> {res['risk_level']}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                v1, v2, v3, v4 = st.columns(4)
                v1.metric("Aggregated Fake Prob", f"{res['fake_prob'] * 100:.2f}%")
                v2.metric("Duration", f"{res['duration_sec']}s")
                v3.metric("Keyframes Sampled", res["frames_sampled"])
                v4.metric("Faces Analyzed", res["faces_analyzed"])

                st.markdown("### Frame-by-Frame Manipulation Timeline")
                timeline_df = pd.DataFrame([
                    {
                        "Timestamp (s)": item["timestamp_sec"],
                        "Fake Probability": item["fake_prob"],
                    }
                    for item in res["timeline"]
                ]).set_index("Timestamp (s)")
                st.line_chart(timeline_df)

                peak = res["peak_frame"]
                st.markdown(
                    f"### Peak Suspicious Frame (`{peak['timestamp_sec']}s` — "
                    f"Fake Prob: `{peak['fake_prob'] * 100:.2f}%`)"
                )
                pc1, pc2, pc3 = st.columns(3)
                with pc1:
                    st.image(peak["annotated_frame"], caption="Peak Frame Context", use_container_width=True)
                with pc2:
                    st.image(peak["face_pil"], caption="Peak Face Crop", use_container_width=True)
                with pc3:
                    st.image(peak["gradcam_pil"], caption="Peak Grad-CAM Heatmap", use_container_width=True)

        if os.path.exists(tfile.name):
            os.remove(tfile.name)

with tab_metrics:
    st.subheader("EfficientNet-B0 Transfer Learning Performance")
    st.write(
        "The model was fine-tuned on a balanced subset of `manjilkarki/deepfake-and-real-images` "
        "(10,000 balanced training images across `Fake` and `Real` classes)."
    )
    curves_path = "models/training_curves.png"
    if os.path.exists(curves_path):
        st.image(curves_path, caption="Training vs. Validation Loss & Accuracy Curves", use_container_width=True)
    else:
        st.info("Training curves plot not found at `models/training_curves.png`.")

    st.markdown(
        """
        ### Iterative Optimization Summary
        | Experiment | Train Samples | Learning Rate | Best Val Accuracy | Notes |
        | :--- | :---: | :---: | :---: | :--- |
        | **v1 (Baseline)** | 5,000 | `3e-4` | **79.50%** | Overfit rapidly after Epoch 1 |
        | **v2 (Tuned)** | 10,000 | `8e-5` | **93.60%** | Smooth convergence, +14.1% gain |
        | **v3 (Robust — Deployed)** | 10,000 | `3e-5` | **94.05%** | Fine-tuned from v2 with JPEG compression, blur, color jitter & random crop; reduced smartphone false positives |
        """
    )

    st.markdown("### Quantitative Evaluation (Full Validation Set — 39,428 Images)")
    eval_json_path = "models/evaluation_metrics.json"
    if os.path.exists(eval_json_path):
        with open(eval_json_path) as f:
            eval_data = json.load(f)

        c1, c2, c3 = st.columns(3)
        c1.metric("Validation Accuracy", f"{eval_data['accuracy'] * 100:.2f}%")
        c2.metric("ROC-AUC Score", f"{eval_data['roc_auc']:.4f}")
        c3.metric("Images Evaluated", f"{eval_data['samples_evaluated']:,}")

    col_cm, col_roc = st.columns(2)
    if os.path.exists("models/confusion_matrix.png"):
        col_cm.image("models/confusion_matrix.png", caption="Confusion Matrix", use_container_width=True)
    if os.path.exists("models/roc_curve.png"):
        col_roc.image("models/roc_curve.png", caption="ROC Curve (Fake vs. Real)", use_container_width=True)

    if os.path.exists("models/reliability_diagram.png"):
        st.markdown("### Probability Calibration (Temperature Scaling)")
        c1, c2, c3 = st.columns(3)
        c1.metric("Optimal Temperature (T)", "0.9960")
        c2.metric("Raw ECE", "0.0172")
        c3.metric("Calibrated ECE", "0.0171")
        st.image(
            "models/reliability_diagram.png",
            caption="Reliability Diagram — Raw vs. Temperature-Scaled Softmax",
            use_container_width=True,
        )