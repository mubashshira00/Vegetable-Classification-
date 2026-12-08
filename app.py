# =====================================================================
#  Vegetable Classification System  -  HOG + SVM  vs  CNN
#  Streamlit app. Preprocessing is IDENTICAL to the training notebook:
#     PIL open -> RGB -> resize(128,128) -> float32 / 255
#     SVM branch: RGB2GRAY -> HOG(9, (8,8), (2,2), L2-Hys) -> Pipeline(StandardScaler, SVC)
#     CNN branch: (1,128,128,3) float32 in [0,1] -> Keras model -> softmax
# =====================================================================
import os
import time
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from skimage import exposure
from skimage.feature import hog

# ---------------------------------------------------------------------
# Page setup
# ---------------------------------------------------------------------
st.set_page_config(page_title="Vegetable Classification System",
                   page_icon="🥦", layout="wide")

BASE_DIR = Path(__file__).parent
MODEL_DIR = BASE_DIR / "models"
SVM_CANDIDATES = ["hog_svm_model.pkl", "hog_svm_model_1.pkl"]   # either name works
CNN_FILE = "cnn_model.keras"

CLASS_NAMES = ["Cabbage", "Cauliflower", "Potato", "Tomato"]    # label 0,1,2,3 (same as notebook)
IMG_SIZE = 128

# Results taken from your notebook outputs
SVM_TEST_ACC, SVM_VAL_ACC = 86.63, 87.75   # 86.625 rounded
CNN_TEST_ACC = 96.5
SVM_REPORT = {  # test set, support = 200 per class
    "Cabbage": (0.79, 0.86, 0.82), "Cauliflower": (0.90, 0.91, 0.90),
    "Potato": (0.87, 0.84, 0.85), "Tomato": (0.92, 0.85, 0.89)}
CNN_REPORT = {
    "Cabbage": (0.96, 0.98, 0.97), "Cauliflower": (0.92, 0.98, 0.95),
    "Potato": (1.00, 0.99, 1.00), "Tomato": (0.99, 0.91, 0.95)}


# ---------------------------------------------------------------------
# Load BOTH models (cached so they load only once)
# ---------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading HOG+SVM and CNN models ...")
def load_models():
    svm_path = next((MODEL_DIR / n for n in SVM_CANDIDATES if (MODEL_DIR / n).exists()), None)
    cnn_path = MODEL_DIR / CNN_FILE
    errors = []
    if svm_path is None:
        errors.append(f"HOG+SVM model not found. Put `{SVM_CANDIDATES[0]}` inside the `models/` folder.")
    if not cnn_path.exists():
        errors.append(f"CNN model not found. Put `{CNN_FILE}` inside the `models/` folder.")
    if errors:
        return None, None, errors

    import tensorflow as tf  # imported here so the page appears fast
    svm = joblib.load(svm_path)
    cnn = tf.keras.models.load_model(cnn_path)

    # Optional: small model that exposes the first Conv layer (for visualisation only)
    try:
        conv1 = tf.keras.Model(inputs=cnn.inputs, outputs=cnn.layers[0].output)
    except Exception:
        conv1 = None
    return (svm, cnn, conv1), svm_path.name, []


loaded, svm_name, load_errors = load_models()
if load_errors:
    st.error("Model files are missing:")
    for e in load_errors:
        st.write("•", e)
    st.stop()
svm_model, cnn_model, conv1_model = loaded


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------
def step_box(number, title, what, why, expected, actual=None):
    """Right-hand explanation card for one pipeline step."""
    st.markdown(f"##### Step {number}: {title}")
    st.markdown(f"**What:** {what}")
    st.markdown(f"**Why:** {why}")
    st.markdown(f"**Expected output:** {expected}")
    if actual:
        st.success(f"**Actual output now:** {actual}")


def preprocess(pil_img):
    """Exactly the notebook preprocessing."""
    rgb = pil_img.convert("RGB")
    resized = rgb.resize((IMG_SIZE, IMG_SIZE))
    arr = np.array(resized).astype("float32") / 255.0
    return rgb, resized, arr


def run_svm(arr):
    t = time.perf_counter()
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    feats, hog_img = hog(gray, orientations=9, pixels_per_cell=(8, 8),
                         cells_per_block=(2, 2), block_norm="L2-Hys",
                         visualize=True)
    x = feats.reshape(1, -1)
    pred = int(svm_model.predict(x)[0])
    scores = svm_model.decision_function(x)[0]   # SVC has no probabilities -> margin scores
    ms = (time.perf_counter() - t) * 1000
    return gray, feats, hog_img, pred, scores, ms


def run_cnn(arr):
    t = time.perf_counter()
    probs = cnn_model.predict(np.expand_dims(arr, 0), verbose=0)[0]
    ms = (time.perf_counter() - t) * 1000
    return probs, int(np.argmax(probs)), ms


# ---------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------
with st.sidebar:
    st.header("🥦 Models loaded")
    st.success(f"✅ HOG + SVM  (`{svm_name}`)")
    st.success(f"✅ CNN  (`{CNN_FILE}`)")
    st.markdown("**Classes**")
    for i, n in enumerate(CLASS_NAMES):
        st.write(f"{i} = {n}")
    st.divider()
    st.markdown("**Input size:** 128 × 128 RGB")
    st.markdown("**Dataset:** Kaggle *vegetable-image-dataset* (4 selected classes)")

# ---------------------------------------------------------------------
# Header + tabs
# ---------------------------------------------------------------------
st.title("🥦 Vegetable Classification System")
st.write("Real-time image classification with two models: "
         "**HOG + SVM** (hand-crafted features) and **CNN** (learned features).")

tab_live, tab_perf, tab_train = st.tabs(
    ["🔴 Live Prediction (step by step)", "📊 Model Performance", "🧠 How the models were trained"])

# =====================================================================
# TAB 1 : LIVE PREDICTION
# =====================================================================
with tab_live:
    source = st.radio("Choose image source", ["Upload an image", "Use camera"], horizontal=True)
    if source == "Upload an image":
        file = st.file_uploader("Choose a vegetable image", type=["jpg", "jpeg", "png"])
    else:
        file = st.camera_input("Take a picture of a vegetable")

    if file is None:
        st.info("Upload or capture an image of a **Cabbage, Cauliflower, Potato or Tomato**. "
                "Prediction runs automatically, no button needed.")
    else:
        original = Image.open(file)
        rgb, resized, arr = preprocess(original)

        # ---------------- COMMON STEPS ----------------
        st.markdown("## Common preprocessing (used by both models)")

        c1, c2 = st.columns([1, 1])
        with c1:
            st.image(rgb, caption=f"Original image  {original.size[0]}×{original.size[1]}", width=320)
        with c2:
            step_box(1, "Image input",
                     "The image you uploaded/captured is read and converted to RGB (3 colour channels).",
                     "Models need a consistent colour format. PNGs with transparency or grayscale files are fixed here.",
                     "A normal colour picture, shown on the left.",
                     f"size {original.size[0]}×{original.size[1]}, mode converted to RGB")
        st.divider()

        c1, c2 = st.columns([1, 1])
        with c1:
            st.image(resized, caption="Resized 128×128", width=256)
        with c2:
            step_box(2, "Resize to 128 × 128",
                     "Every image is resized to 128 × 128 pixels.",
                     "Both models were trained on 128×128 images. The input shape must be identical or prediction fails/degrades.",
                     "Image shape (128, 128, 3).",
                     f"shape = {np.array(resized).shape}")
        st.divider()

        c1, c2 = st.columns([1, 1])
        with c1:
            st.write("First 3×3 pixel values of the red channel (after scaling):")
            st.dataframe(pd.DataFrame(arr[:3, :3, 0]).round(3))
        with c2:
            step_box(3, "Normalize pixels (÷ 255)",
                     "Pixel values 0–255 are divided by 255 and stored as float32.",
                     "Small, uniform values make training and prediction stable. The same scaling was used in training.",
                     "All values between 0.0 and 1.0.",
                     f"min = {arr.min():.3f}, max = {arr.max():.3f}, dtype = {arr.dtype}")

        # ---------------- RUN BOTH MODELS ----------------
        gray, feats, hog_img, svm_pred, svm_scores, svm_ms = run_svm(arr)
        cnn_probs, cnn_pred, cnn_ms = run_cnn(arr)

        # ---------------- MODEL 1 : HOG + SVM ----------------
        st.markdown("## 🅰️ Model 1: HOG + SVM")

        c1, c2 = st.columns([1, 1])
        with c1:
            st.image(np.clip(gray, 0, 1), caption="Grayscale", width=256, clamp=True)
        with c2:
            step_box("4A", "Convert to grayscale",
                     "RGB image is converted to one brightness channel.",
                     "HOG looks at edges and shapes (gradients), not colour, so one channel is enough.",
                     "Image shape (128, 128).",
                     f"shape = {gray.shape}")
        st.divider()

        c1, c2 = st.columns([1, 1])
        with c1:
            hog_vis = exposure.rescale_intensity(hog_img, in_range=(0, 10))
            st.image(hog_vis, caption="HOG visualisation (edge directions)", width=256, clamp=True)
        with c2:
            step_box("5A", "HOG feature extraction",
                     "Histogram of Oriented Gradients: 9 orientations, 8×8-pixel cells, 2×2-cell blocks, L2-Hys normalisation.",
                     "Turns the picture into numbers describing its shape/texture. This is the hand-crafted feature set the SVM learns from.",
                     "A vector of 8100 numbers (15×15 blocks × 2×2 cells × 9 bins).",
                     f"feature vector length = {len(feats)}")
        st.divider()

        c1, c2 = st.columns([1, 1])
        with c1:
            st.bar_chart(pd.DataFrame({"SVM decision score": svm_scores}, index=CLASS_NAMES))
            st.caption("Higher score = SVM is more confident in that class. These are margin scores, "
                       "not probabilities (the SVM was trained without probability output).")
        with c2:
            step_box("6A", "StandardScaler + Linear SVM prediction",
                     "Features are standardised (using the training mean/std), then a linear SVM picks the class with the highest score.",
                     "Standardising keeps all 8100 features on the same scale; the SVM then finds the best separating boundary between the 4 vegetables.",
                     "One class name, the one with the highest score.",
                     f"**{CLASS_NAMES[svm_pred]}**  ({svm_ms:.0f} ms)")

        # ---------------- MODEL 2 : CNN ----------------
        st.markdown("## 🅱️ Model 2: CNN")

        c1, c2 = st.columns([1, 1])
        with c1:
            if conv1_model is not None:
                try:
                    fmap = conv1_model.predict(np.expand_dims(arr, 0), verbose=0)[0]
                    cols = st.columns(4)
                    for k in range(4):
                        ch = fmap[:, :, k]
                        ch = (ch - ch.min()) / (ch.max() - ch.min() + 1e-8)
                        cols[k].image(ch, caption=f"Filter {k + 1}", clamp=True)
                    st.caption("What the first 4 of 32 filters in the first Conv layer 'see'.")
                except Exception:
                    st.write("Feature maps unavailable.")
            else:
                st.write("Feature maps unavailable.")
        with c2:
            step_box("4B", "Feed RGB image into the CNN",
                     "The 128×128×3 colour tensor goes through 3 Conv+MaxPool blocks (32, 64, 128 filters), then Flatten → Dense(128) → Dropout(0.5) → Dense(4, softmax).",
                     "Unlike HOG, the CNN learns its own features (edges → textures → shapes) directly from colour pixels.",
                     "Input tensor (1, 128, 128, 3).",
                     f"input shape = {np.expand_dims(arr, 0).shape}")
        st.divider()

        c1, c2 = st.columns([1, 1])
        with c1:
            st.bar_chart(pd.DataFrame({"CNN probability": cnn_probs}, index=CLASS_NAMES))
        with c2:
            step_box("5B", "Softmax probabilities → prediction",
                     "The last layer outputs 4 probabilities that add up to 1; the largest is the predicted class.",
                     "Gives not only the answer but also how sure the CNN is.",
                     "4 probabilities summing to 1.0 and the top class.",
                     f"**{CLASS_NAMES[cnn_pred]}** with {cnn_probs[cnn_pred] * 100:.2f}% confidence  ({cnn_ms:.0f} ms)")

        # ---------------- FINAL RESULT ----------------
        st.markdown("## ✅ Final prediction")
        r1, r2 = st.columns(2)
        with r1:
            st.info("HOG + SVM prediction")
            st.success(f"{CLASS_NAMES[svm_pred]}")
            st.caption(f"Time: {svm_ms:.0f} ms  |  Test accuracy: {SVM_TEST_ACC:.2f}%")
        with r2:
            st.info("CNN prediction")
            st.success(f"{CLASS_NAMES[cnn_pred]}  ({cnn_probs[cnn_pred] * 100:.1f}%)")
            st.caption(f"Time: {cnn_ms:.0f} ms  |  Test accuracy: {CNN_TEST_ACC:.2f}%")

        if svm_pred == cnn_pred:
            st.success("Both models predicted the same vegetable!")
        else:
            st.warning("The models predicted different vegetables. The CNN has the higher test "
                       "accuracy, but compare the results carefully.")
        if cnn_probs.max() < 0.60:
            st.warning("The CNN is not very confident. The image may not be one of the 4 trained "
                       "vegetables, or it may be unclear / badly lit.")

# =====================================================================
# TAB 2 : PERFORMANCE
# =====================================================================
with tab_perf:
    st.subheader("Test-set accuracy (800 unseen images, 200 per class)")
    m1, m2, m3 = st.columns(3)
    m1.metric("HOG + SVM (test)", f"{SVM_TEST_ACC:.2f}%")
    m2.metric("CNN (test)", f"{CNN_TEST_ACC:.2f}%",
              delta=f"{CNN_TEST_ACC - SVM_TEST_ACC:+.2f}% vs SVM")
    m3.metric("HOG + SVM (validation)", f"{SVM_VAL_ACC:.2f}%")
    st.bar_chart(pd.DataFrame({"Test accuracy (%)": [SVM_TEST_ACC, CNN_TEST_ACC]},
                              index=["HOG + SVM", "CNN"]))

    cols = st.columns(2)
    for col, title, rep in [(cols[0], "HOG + SVM per class", SVM_REPORT),
                            (cols[1], "CNN per class", CNN_REPORT)]:
        with col:
            st.markdown(f"**{title}**")
            st.dataframe(pd.DataFrame(rep, index=["Precision", "Recall", "F1-score"]).T)
    st.caption("Numbers copied from the test classification reports in the training notebook.")

# =====================================================================
# TAB 3 : TRAINING EXPLANATION
# =====================================================================
with tab_train:
    st.subheader("How both models were trained (from the notebook)")
    st.markdown("""
**Dataset:** Kaggle `misrakahmed/vegetable-image-dataset`, 4 classes selected: Cabbage, Cauliflower, Potato, Tomato
(train 1000 per class, validation 200 per class, test 200 per class).

**Shared preprocessing:** resize to 128×128 → RGB → divide by 255.

#### Model 1: HOG + SVM
| Step | What | Why |
|---|---|---|
| Grayscale | `cv2.cvtColor(RGB2GRAY)` | HOG uses edges, not colour |
| HOG | 9 orientations, 8×8 cells, 2×2 blocks, L2-Hys, 8100 features | Hand-crafted shape descriptor |
| Classifier | `make_pipeline(StandardScaler(), SVC(kernel="linear", random_state=42))` | Scale features, then linear decision boundary |
| Result | Validation 87.75%, **Test 86.63%** | |

#### Model 2: CNN
| Layer | Setting |
|---|---|
| Conv2D + MaxPool | 32 filters, 3×3, ReLU, pool 2×2 |
| Conv2D + MaxPool | 64 filters, 3×3, ReLU, pool 2×2 |
| Conv2D + MaxPool | 128 filters, 3×3, ReLU, pool 2×2 |
| Flatten → Dense | 128 units, ReLU |
| Dropout | 0.5 (reduces over-fitting) |
| Output | Dense(4), softmax |

Compiled with Adam, `sparse_categorical_crossentropy`; trained 10 epochs, batch size 32. **Test accuracy 96.50%.**
""")

st.divider()
st.caption("Machine Learning Assignment | HOG + SVM vs CNN")
