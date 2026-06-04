import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import json

st.set_page_config(
    page_title="Deteksi Penyakit Daun Mangga",
    layout="centered"
)

# Load model
model = tf.keras.models.load_model("model_daun_mangga.h5")

# Load label kelas
with open("class_indices.json", "r") as f:
    class_indices = json.load(f)

class_names = {v: k for k, v in class_indices.items()}

# Solusi penanganan tiap kelas
solutions = {
    "Anthracnose": "Pangkas daun yang terinfeksi, hindari kelembapan berlebih, dan gunakan fungisida sesuai anjuran.",
    "Bacterial_Canker": "Buang bagian tanaman yang terinfeksi, jaga kebersihan area tanam, dan gunakan bakterisida sesuai kebutuhan.",
    "Cutting_Weevil": "Lakukan pengendalian hama, bersihkan area sekitar tanaman, dan gunakan insektisida sesuai anjuran.",
    "Die_Back": "Pangkas bagian tanaman yang mengering atau mati, perbaiki sanitasi tanaman, dan berikan nutrisi yang cukup.",
    "Gall_Midge": "Kendalikan hama penyebab gall midge, buang daun yang terserang parah, dan gunakan insektisida sesuai anjuran.",
    "Healthy": "Daun terdeteksi sehat. Tetap lakukan penyiraman teratur, pencahayaan cukup, dan pemantauan berkala.",
    "Powdery_Mildew": "Kurangi kelembapan, pastikan sirkulasi udara baik, dan gunakan fungisida jika gejala semakin parah.",
    "Sooty_Mould": "Bersihkan daun dari lapisan jamur, kendalikan serangga penghasil embun madu, dan jaga kebersihan tanaman."
}


# Header
st.markdown(
    """
    <h1 style='text-align: center; color: #2E7D32;'>
        Sistem Deteksi Penyakit Daun Mangga
    </h1>
    
    """,
    unsafe_allow_html=True
)

st.markdown("---")

# Upload gambar
st.subheader("Upload Gambar Daun")
uploaded_file = st.file_uploader(
    "Pilih gambar daun mangga",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    img = Image.open(uploaded_file).convert("RGB")

    st.markdown("### Preview Gambar")
    st.image(img, caption="Gambar yang diupload", use_container_width=True)

    # Pre-processing gambar input
    img_resized = img.resize((128, 128))
    img_array = np.array(img_resized) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Prediksi
    prediction = model.predict(img_array)
    predicted_index = np.argmax(prediction)
    confidence = np.max(prediction) * 100
    predicted_class = class_names[predicted_index]

    st.markdown("---")
    st.subheader("Hasil Deteksi")

    st.success(f"Jenis Penyakit: {predicted_class}")
    st.info(f"Tingkat Keyakinan: {confidence:.2f}%")

    st.subheader("Rekomendasi Penanganan")
    st.write(solutions.get(predicted_class, "Solusi belum tersedia untuk kelas ini."))

    
else:
    st.warning("Silakan upload gambar daun mangga terlebih dahulu.")