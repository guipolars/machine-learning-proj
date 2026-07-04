import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

# ------------------------------------------------------------------
# Page config
# ------------------------------------------------------------------
st.set_page_config(
    page_title="Hurricane Damage Classifier",
    page_icon="🌀",
    layout="wide",
)

MODEL_PATH = "Hurricane_Damage_MobileNetV2.keras"
IMG_SIZE = (224, 224)

# Class mapping from training: {'damage': 0, 'no_damage': 1}
# The sigmoid output is P(no_damage).
DAMAGE_LABEL = "Damage"
NO_DAMAGE_LABEL = "No Damage"


# ------------------------------------------------------------------
# Model loading (cached so it only happens once)
# ------------------------------------------------------------------
@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)


def preprocess(image: Image.Image) -> np.ndarray:
    """Match the training pipeline: RGB, 224x224, rescale 1/255."""
    image = image.convert("RGB").resize(IMG_SIZE)
    arr = np.array(image, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)


def predict(model, image: Image.Image):
    """Returns (label, confidence, p_no_damage)."""
    p_no_damage = float(model.predict(preprocess(image), verbose=0)[0][0])
    if p_no_damage >= 0.5:
        return NO_DAMAGE_LABEL, p_no_damage, p_no_damage
    return DAMAGE_LABEL, 1.0 - p_no_damage, p_no_damage


# ------------------------------------------------------------------
# Sidebar — model info
# ------------------------------------------------------------------
with st.sidebar:
    st.title("🌀 About")
    st.markdown(
        """
        This app classifies **satellite images** of buildings as
        **damaged** or **not damaged** by hurricanes.

        **Model:** MobileNetV2 (transfer learning)
        **Dataset:** [Satellite Images of Hurricane Damage](https://www.kaggle.com/datasets/kmader/satellite-images-of-hurricane-damage)
        (post-Hurricane Harvey, Texas)

        **Test accuracy:** 91.45%
        """
    )
    st.divider()
    show_performance = st.checkbox("Show model performance charts", value=False)


# ------------------------------------------------------------------
# Main page
# ------------------------------------------------------------------
st.title("🌀 Hurricane Damage Classifier")
st.markdown(
    "Upload one or more satellite images and the model will predict "
    "whether each building/area shows **hurricane damage**."
)

model = load_model()

uploaded_files = st.file_uploader(
    "Upload satellite image(s)",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=True,
)

if uploaded_files:
    for uploaded in uploaded_files:
        image = Image.open(uploaded)
        label, confidence, p_no_damage = predict(model, image)

        col_img, col_result = st.columns([1, 1])

        with col_img:
            st.image(image, caption=uploaded.name, use_container_width=True)

        with col_result:
            if label == DAMAGE_LABEL:
                st.error(f"### 🔴 {label}")
            else:
                st.success(f"### 🟢 {label}")

            st.metric("Confidence", f"{confidence:.1%}")
            st.progress(confidence)

            with st.expander("Details"):
                st.write(f"P(No Damage) = `{p_no_damage:.4f}`")
                st.write(f"P(Damage) = `{1 - p_no_damage:.4f}`")
                st.caption(
                    "The model outputs P(No Damage); values below 0.5 "
                    "are classified as Damage."
                )

        st.divider()
else:
    st.info("👆 Upload a satellite image to get started.")


# ------------------------------------------------------------------
# Performance section
# ------------------------------------------------------------------
if show_performance:
    st.header("📊 Model Performance")
    c1, c2, c3 = st.columns(3)
    for col, (path, caption) in zip(
        (c1, c2, c3),
        [
            ("accuracy.png", "Training vs Validation Accuracy"),
            ("loss.png", "Training vs Validation Loss"),
            ("confusion_matrix.png", "Confusion Matrix (test set)"),
        ],
    ):
        try:
            with col:
                st.image(path, caption=caption, use_container_width=True)
        except Exception:
            col.warning(f"{path} not found")
