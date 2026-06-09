"""
app.py
------
Streamlit web interface for the Signature Verification system.

Launch via:
    python run.py app --model model.pth
or directly:
    streamlit run app.py -- --model model.pth
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st
import torch
from PIL import Image

# Allow running from the project root
sys.path.insert(0, os.path.dirname(__file__))

from src.model   import SiameseNetwork
from src.predict import predict_signature, DEFAULT_THRESHOLD

# ---------------------------------------------------------------------------
# Parse arguments forwarded by run.py
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",     default="model.pth")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    # Streamlit injects its own args; ignore unknown ones
    return parser.parse_known_args()[0]


args = parse_args()


# ---------------------------------------------------------------------------
# Load model (cached so it is not reloaded on every rerun)
# ---------------------------------------------------------------------------

@st.cache_resource
def load_model(model_path: str, threshold: float):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(model_path, map_location=device)
    model = SiameseNetwork().to(device)

    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        model.load_state_dict(checkpoint["state_dict"])
        saved_threshold = checkpoint.get("threshold", threshold)
    else:
        model.load_state_dict(checkpoint)
        saved_threshold = threshold

    model.eval()
    return model, device, saved_threshold


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Signature Verification",
    page_icon="✍️",
    layout="centered",
)

st.title("✍️ Signature Verification")
st.markdown(
    "Upload a **reference (genuine)** signature and a **test** signature. "
    "The model will tell you whether the test signature is genuine or forged."
)

# Sidebar: model settings
with st.sidebar:
    st.header("⚙️ Settings")
    model_path = st.text_input("Model path", value=args.model)
    threshold  = st.number_input(
        "Decision threshold",
        value=args.threshold,
        min_value=0.0,
        step=0.01,
        help="Pairs with distance < threshold are classified as genuine.",
    )

if not os.path.exists(model_path):
    st.error(f"Model file not found: **{model_path}**\n\nTrain a model first:\n```\npython run.py train --data CEDAR/CEDAR --save model.pth\n```")
    st.stop()

model, device, saved_threshold = load_model(model_path, threshold)

# Use sidebar threshold if user changed it; otherwise use saved one
active_threshold = threshold if threshold != args.threshold else saved_threshold

st.info(f"Model loaded · device: **{device}** · threshold: **{active_threshold:.4f}**")

# Upload widgets
col1, col2 = st.columns(2)
with col1:
    st.subheader("Reference Signature")
    ref_file = st.file_uploader("Upload genuine signature", type=["png", "jpg", "jpeg"], key="ref")
    if ref_file:
        ref_img = Image.open(ref_file)
        st.image(ref_img, caption="Reference", use_container_width=True)

with col2:
    st.subheader("Test Signature")
    test_file = st.file_uploader("Upload test signature", type=["png", "jpg", "jpeg"], key="test")
    if test_file:
        test_img = Image.open(test_file)
        st.image(test_img, caption="Test", use_container_width=True)

st.divider()

if ref_file and test_file:
    if st.button("🔍 Verify Signature", use_container_width=True, type="primary"):
        with st.spinner("Comparing signatures …"):
            result = predict_signature(
                model,
                Image.open(ref_file),
                Image.open(test_file),
                device,
                threshold=active_threshold,
            )

        dist       = result["distance"]
        is_genuine = result["is_genuine"]

        st.metric("Euclidean Distance", f"{dist:.4f}", help="Lower = more similar")

        if is_genuine:
            st.success("## ✅ Signature is Genuine")
            st.markdown(
                f"The distance **{dist:.4f}** is below the threshold **{active_threshold:.4f}**, "
                "so the signatures are considered to match."
            )
        else:
            st.error("## ❌ Signature is Forged")
            st.markdown(
                f"The distance **{dist:.4f}** exceeds the threshold **{active_threshold:.4f}**, "
                "so the test signature does not match the reference."
            )

        # Visual distance bar
        import math
        bar_max = active_threshold * 2
        pct     = min(dist / bar_max, 1.0)
        color   = "#2ecc71" if is_genuine else "#e74c3c"
        st.markdown(
            f"""
            <div style="background:#ddd;border-radius:6px;height:20px;margin-top:12px;">
              <div style="width:{pct*100:.1f}%;background:{color};height:20px;border-radius:6px;
                          transition:width .4s ease;display:flex;align-items:center;
                          justify-content:flex-end;padding-right:6px;">
                <span style="color:white;font-size:12px;font-weight:bold;">{dist:.2f}</span>
              </div>
            </div>
            <p style="font-size:12px;color:#888;margin-top:4px;">
              Distance bar (threshold at {active_threshold:.2f}, bar max {bar_max:.2f})
            </p>
            """,
            unsafe_allow_html=True,
        )
else:
    st.info("Please upload both a reference and a test signature to proceed.")
