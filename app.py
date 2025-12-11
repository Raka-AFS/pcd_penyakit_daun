import streamlit as st
import tensorflow as tf
from PIL import Image
from io import BytesIO
import numpy as np
import os

# --- Konfigurasi Global ---
MODEL_PATH = 'mango_disease_model.tflite' # Pastikan file ini ada
CLASS_NAMES_PATH = 'class_names.txt'     # Pastikan file ini ada
IMG_WIDTH = 128
IMG_HEIGHT = 128

# --- Fungsi Pembantu ---

@st.cache_resource
def load_tflite_model(model_path):
    """Memuat model TFLite dari path yang diberikan."""
    try:
        # Load the TFLite model and allocate tensors.
        interpreter = tf.lite.Interpreter(model_path=model_path)
        interpreter.allocate_tensors()
        return interpreter
    except Exception as e:
        st.error(f"Gagal memuat model TFLite: {e}")
        return None

def load_class_names(class_file_path):
    """Memuat nama-nama kelas dari file teks."""
    try:
        with open(class_file_path, 'r') as f:
            class_names = [line.strip() for line in f.readlines()]
        return class_names
    except Exception as e:
        st.error(f"Gagal memuat nama kelas: {e}")
        return None

def preprocess_image(image):
    """Pra-proses gambar untuk input model."""
    # Ubah ukuran gambar
    image = image.resize((IMG_WIDTH, IMG_HEIGHT))
    # Konversi ke array numpy
    img_array = np.array(image)
    # Tambahkan dimensi batch (1, H, W, C)
    img_array = np.expand_dims(img_array, axis=0)
    # Normalisasi (0-1)
    img_array = img_array.astype(np.float32) / 255.0
    return img_array

def run_tflite_inference(interpreter, input_data):
    """Menjalankan inferensi pada model TFLite."""
    # Dapatkan tensor input dan output
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    # Set tensor input
    interpreter.set_tensor(input_details[0]['index'], input_data)

    # Jalankan inferensi
    interpreter.invoke()

    # Dapatkan hasil
    output_data = interpreter.get_tensor(output_details[0]['index'])
    return output_data[0] # Mengembalikan probabilitas


@st.cache_data
def is_mango_leaf(pil_image, green_threshold: float = 0.05):
    """
    Heuristik sederhana untuk mendeteksi apakah gambar kemungkinan besar adalah daun.
    Mengembalikan (is_leaf: bool, green_ratio: float).
    """
    try:
        # Pastikan input adalah PIL Image
        if not isinstance(pil_image, Image.Image):
            pil_image = Image.open(pil_image).convert('RGB')

        arr = np.array(pil_image)
        if arr.ndim != 3 or arr.shape[2] < 3:
            return False, 0.0

        # Ambil kanal warna
        r = arr[:, :, 0].astype(np.int16)
        g = arr[:, :, 1].astype(np.int16)
        b = arr[:, :, 2].astype(np.int16)

        # Kriteria 'hijau' sederhana
        green_mask = (g > (r * 1.05)) & (g > (b * 1.05)) & (g > 40)
        green_ratio = float(np.mean(green_mask))

        return (green_ratio >= green_threshold), green_ratio
    except Exception:
        return False, 0.0

# --- Setup Aplikasi Streamlit ---

st.title("🌿 Pendeteksi Penyakit Daun Mangga (TFLite)")
st.caption("Menggunakan Model Klasifikasi Citra dari Dataset Kaggle")

# Muat Model dan Kelas
interpreter = load_tflite_model(MODEL_PATH)
class_names = load_class_names(CLASS_NAMES_PATH)

if interpreter is None or class_names is None:
    st.stop() # Hentikan jika gagal memuat

# --- Pemilihan Sumber Gambar: Upload atau Kamera ---
source = st.radio("Pilih sumber gambar:", ("Upload File", "Camera (ambil foto)"))

uploaded_file = None
camera_image = None

if source == "Upload File":
    uploaded_file = st.file_uploader(
        "Pilih/Upload Gambar Daun Mangga",
        type=['jpg', 'jpeg', 'png']
    )
    selected = uploaded_file
else:
    camera_image = st.camera_input("Ambil Foto Daun Mangga menggunakan Kamera")
    selected = camera_image

if selected is not None:
    # Muat ke PIL Image untuk diproses
    try:
        pil_img = Image.open(selected).convert('RGB')
    except Exception:
        st.error("Gagal memuat gambar. Pastikan format file didukung.")
        pil_img = None

    if pil_img is not None:
        st.image(pil_img, caption='Gambar yang Dipilih', use_column_width=True)

        # Periksa apakah gambar mengandung daun mangga (heuristik hijau)
        is_leaf, green_ratio = is_mango_leaf(pil_img)

        if not is_leaf:
            st.warning(f"⚠️ Gambar ini kemungkinan BUKAN daun mangga (rasio hijau: {green_ratio:.2%}).")
            st.info("Jika yakin ingin melanjutkan prediksi, centang opsi di bawah.")

        force = st.checkbox("Lanjutkan prediksi meski bukan daun (paksa)")

        # Untuk sumber Kamera, jalankan otomatis setelah user mengambil foto.
        if source == "Camera (ambil foto)":
            run_prediction = True
        else:
            run_prediction = st.button("🔬 Dapatkan Prediksi")

        if run_prediction and (is_leaf or force):
            st.subheader("Hasil Prediksi:")
            with st.spinner('Memproses dan memprediksi...'):
                input_tensor = preprocess_image(pil_img)

                # Inferensi
                predictions = run_tflite_inference(interpreter, input_tensor)

                # Ambil Kelas Tertinggi
                predicted_class_index = np.argmax(predictions)
                confidence = predictions[predicted_class_index]
                predicted_class_name = class_names[predicted_class_index]

                # Tampilkan Hasil
                st.success(f"Penyakit Terdeteksi: **{predicted_class_name}**")
                st.info(f"Keyakinan (Confidence): **{confidence*100:.2f}%**")

            # Detail probabilitas
            st.markdown("---")
            st.subheader("Detail Probabilitas Semua Kelas")
            results = {name: pred for name, pred in zip(class_names, predictions)}
            sorted_results = dict(sorted(results.items(), key=lambda item: item[1], reverse=True))
            for name, pred in sorted_results.items():
                st.write(f"**{name}**: {pred*100:.2f}%")
        elif run_prediction and not is_leaf and not force:
            st.info("Prediksi dibatalkan karena gambar bukan daun. Centang opsi 'Lanjutkan prediksi meski bukan daun (paksa)' untuk memaksa prediksi.")

st.markdown("---")
st.markdown("Aplikasi dibuat menggunakan **Streamlit** dan model **TensorFlow Lite (TFLite)**.")