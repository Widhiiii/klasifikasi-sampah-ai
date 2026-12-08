import json
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

# Konfigurasi halaman web
st.set_page_config(
    page_title="Klasifikasi Jenis Sampah AI",
    page_icon="♻️",
    layout="centered"
)

st.title("♻️ Klasifikasi Jenis Sampah Otomatis")
st.write(
    "Aplikasi klasifikasi sampah (**Organik**, **Anorganik**, dan **B3**) "
    "menggunakan model **Transfer Learning (MobileNetV2)** untuk edukasi lingkungan."
)

# Memuat model dan daftar label kelas (di-cache agar cepat)
@st.cache_resource
def load_model_and_labels():
    model = tf.keras.models.load_model("model_terbaik.keras")
    try:
        with open("class_names.json", "r") as f:
            class_names = json.load(f)
    except FileNotFoundError:
        class_names = ["ANORGANIK", "B3", "ORGANIK"]
    return model, class_names

model, class_names = load_model_and_labels()

# Pilihan input gambar: unggah file atau foto langsung dari kamera
sumber = st.radio("Pilih metode input gambar:", ["Unggah Gambar", "Kamera Langsung"], horizontal=True)

if sumber == "Unggah Gambar":
    uploaded_file = st.file_uploader("Pilih foto sampah (JPG/JPEG/PNG)", type=["jpg", "jpeg", "png"])
else:
    uploaded_file = st.camera_input("Ambil foto sampah")

if uploaded_file is not None:
    # Tampilkan gambar yang diunggah
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Gambar Input", use_container_width=True)

    # Preprocessing ukuran 224x224 (rescaling sudah tertanam di dalam model)
    img_resized = image.resize((224, 224))
    img_array = np.array(img_resized, dtype=np.float32)
    img_batch = np.expand_dims(img_array, axis=0)

    # Prediksi kelas
    predictions = model.predict(img_batch, verbose=0)[0]
    predicted_idx = int(np.argmax(predictions))
    predicted_class = class_names[predicted_idx]
    confidence = float(predictions[predicted_idx]) * 100

    # Tampilkan hasil utama
    st.subheader("Hasil Prediksi")
    st.success(f"**Kategori Sampah:** {predicted_class} ({confidence:.2f}%)")

    # Tampilkan rincian probabilitas semua kelas
    st.write("**Detail Probabilitas per Kelas:**")
    prob_dict = {class_names[i]: float(predictions[i]) for i in range(len(class_names))}
    st.bar_chart(prob_dict)