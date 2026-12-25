import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image, ImageOps

st.set_page_config(
    page_title="Handwritten Digit Recognition",
    page_icon="🔢",
    layout="centered"
)

st.title("🔢 Handwritten Digit Recognition")
st.write("Upload a handwritten digit image and let AI recognize it.")

@st.cache_resource
def load_model():
    return tf.keras.models.load_model("results/digit_model.keras")

model = load_model()

uploaded_file = st.file_uploader(
    "Upload your digit image",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:
    img = Image.open(uploaded_file).convert("L")
    img = ImageOps.invert(img)
    img = ImageOps.autocontrast(img)

    bbox = img.getbbox()
    if bbox:
        img = img.crop(bbox)

    img.thumbnail((22, 22))

    canvas = Image.new("L", (28, 28), 0)
    x = (28 - img.width) // 2
    y = (28 - img.height) // 2
    canvas.paste(img, (x, y))

    img_array = np.array(canvas) / 255.0
    img_array = img_array.reshape(1, 28, 28)

    prediction = model.predict(img_array)
    digit = np.argmax(prediction)

    st.image(uploaded_file, caption="Uploaded Image", width=200)
    st.success(f"Predicted Digit: {digit}")