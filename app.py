import streamlit as st
import cv2
import numpy as np
from PIL import Image
import tensorflow as tf

# ---------------------------
# Load MobileNetV2 Model
# ---------------------------
model = tf.keras.applications.MobileNetV2(weights="imagenet")
input_size = (224, 224)

# ---------------------------
# Streamlit UI
# ---------------------------
st.set_page_config(page_title="MobileNet Real-Time Classifier", layout="wide")
st.title("📱 MobileNet – Real-Time Image Classification")

st.write("Upload an image or use your webcam for real-time predictions.")

# Sidebar
mode = st.sidebar.radio("Select Mode", ["Upload Image", "Use Webcam"])


# ---------------------------
# Helper: Preprocess Function
# ---------------------------
def preprocess(img):
    img = img.resize(input_size)
    img = tf.keras.preprocessing.image.img_to_array(img)
    img = np.expand_dims(img, axis=0)
    return tf.keras.applications.mobilenet_v2.preprocess_input(img)


# ---------------------------
# UPLOAD IMAGE MODE
# ---------------------------
if mode == "Upload Image":
    uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

    if uploaded:
        img = Image.open(uploaded).convert("RGB")
        st.image(img, caption="Uploaded Image", width=400)

        processed = preprocess(img)
        preds = model.predict(processed)
        decoded = tf.keras.applications.mobilenet.decode_predictions(preds, top=3)[0]

        st.subheader("🔍 Top Predictions")
        for c_id, label, score in decoded:
            st.write(f"**{label}** — {score*100:.2f}%")

# ---------------------------
# REAL-TIME WEBCAM MODE
# ---------------------------
else:
    stframe = st.empty()

    camera = cv2.VideoCapture(0)

    while True:
        ret, frame = camera.read()
        if not ret:
            st.write("Camera not found!")
            break

        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        processed = preprocess(img)
        preds = model.predict(processed)
        label = tf.keras.applications.mobilenet.decode_predictions(preds, top=1)[0][0][1]

        # Display label on frame
        cv2.putText(
            frame,
            f"{label}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2,
        )

        stframe.image(frame, channels="BGR")

        # Stop button
        if st.button("Stop Webcam"):
            break

    camera.release()
