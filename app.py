import json

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

st.set_page_config(
    page_title="Klasifikasi Sampah",
    page_icon="♻️",
    layout="centered",
)


@st.cache_resource
def load_model_and_labels():
    model = tf.keras.models.load_model("model_terbaik.keras")
    try:
        with open("class_names.json", "r") as file:
            class_names = json.load(file)
    except FileNotFoundError:
        class_names = ["ANORGANIK", "B3", "ORGANIK"]
    return model, class_names


model, class_names = load_model_and_labels()

st.title("Klasifikasi Sampah ♻️")
st.caption("Unggah foto atau ambil gambar untuk mengetahui kategori sampah.")

source = st.radio(
    "Pilih sumber gambar",
    ["Unggah gambar", "Kamera"],
    horizontal=True,
)

if source == "Unggah gambar":
    uploaded_file = st.file_uploader(
        "Pilih gambar",
        type=["jpg", "jpeg", "png"],
    )
else:
    uploaded_file = st.camera_input("Ambil foto sampah")

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    resized_image = image.resize((224, 224))
    image_array = np.array(resized_image, dtype=np.float32)
    image_batch = np.expand_dims(image_array, axis=0)

    predictions = model.predict(image_batch, verbose=0)[0]
    predicted_index = int(np.argmax(predictions))
    predicted_class = class_names[predicted_index]
    confidence = float(predictions[predicted_index])

    st.divider()
    image_column, result_column = st.columns(2)

    with image_column:
        st.image(image, caption="Gambar yang dianalisis", use_container_width=True)

    with result_column:
        st.subheader("Hasil")
        st.success(f"{predicted_class} · {confidence:.1%}")
        st.write("Probabilitas tiap kategori")

        for index, class_name in enumerate(class_names):
            score = float(predictions[index])
            st.caption(f"{class_name}: {score:.1%}")
            st.progress(min(max(score, 0.0), 1.0))
