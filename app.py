import streamlit as st
import tensorflow as tf
import numpy as np
import cv2
import matplotlib.pyplot as plt
from PIL import Image

# --- KONFIGURASI HALAMAN ---
st.set_page_config(page_title="Deteksi TBC AI", layout="wide")

st.title("🩺 Sistem Deteksi TBC Paru & Visualisasi Grad-CAM")
st.write("Unggah foto rontgen dada untuk analisis otomatis.")

# --- 1. LOAD MODEL ---
@st.cache_resource
def load_my_model():
    # Pastikan file model Anda ada di folder yang sama dengan app.py
    return tf.keras.models.load_model('model_tbc_final_densenet.keras')

try:
    model = load_my_model()
except Exception as e:
    st.error(f"Gagal memuat model. Pastikan file 'model_tbc_final_densenet.keras' ada di folder yang sama. Error: {e}")

# --- 2. FUNGSI GRAD-CAM & PREPROCESS ---

def preprocess_image(img_array):
    img = cv2.resize(img_array, (224, 224))
    img = img / 255.0
    return np.expand_dims(img, axis=0)

def make_gradcam_heatmap(img_array, model, last_conv_layer_name="relu"):
    # Force call model agar tensor terinisialisasi (penting untuk Keras 3)
    _ = model(img_array)
    
    base_model = model.get_layer('densenet121')
    target_layer = base_model.get_layer(last_conv_layer_name)
    
    grad_model = tf.keras.models.Model(
        inputs=[base_model.input],
        outputs=[target_layer.output, base_model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, base_preds = grad_model(img_array)
        # Menghubungkan output base_model ke layer klasifikasi atas secara manual
        final_output = base_preds
        for layer in model.layers[1:]:
            final_output = layer(final_output)
        loss = final_output[:, 0]

    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap).numpy()

    # Normalisasi 0-1
    heatmap = np.maximum(heatmap, 0) / (np.max(heatmap) + 1e-10)
    return heatmap

def apply_mask_gradcam(original_img, heatmap, alpha=0.5, threshold=0.4):
    # Resize gambar asli untuk background
    img = cv2.resize(original_img, (224, 224))
    
    # Resize heatmap agar sinkron dengan gambar (mencegah error boolean index)
    heatmap_rescaled = cv2.resize(heatmap, (224, 224), interpolation=cv2.INTER_CUBIC)
    
    # Bersihkan noise dengan threshold
    heatmap_rescaled[heatmap_rescaled < threshold] = 0
    
    # Pewarnaan Heatmap
    heatmap_255 = np.uint8(255 * heatmap_rescaled)
    jet = plt.get_cmap("jet")
    jet_colors = jet(np.arange(256))[:, :3]
    jet_heatmap = jet_colors[heatmap_255]
    jet_heatmap = np.uint8(255 * jet_heatmap)

    # Masking: Hanya beri warna pada area di atas threshold
    mask = heatmap_rescaled > 0
    mask_3ch = np.stack([mask] * 3, axis=-1)
    
    superimposed_img = img.copy().astype(float)
    # Blending (pencampuran warna) hanya pada area mask
    superimposed_img[mask_3ch] = (jet_heatmap[mask_3ch].astype(float) * alpha) + \
                                 (img[mask_3ch].astype(float) * (1 - alpha))
    
    return np.uint8(np.clip(superimposed_img, 0, 255))

# --- 3. ANTARMUKA UNGGAH ---
uploaded_file = st.file_uploader("Pilih gambar rontgen...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Load gambar
    image = Image.open(uploaded_file).convert('RGB')
    img_array = np.array(image)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.image(image, caption="Gambar yang Diunggah", use_container_width=True)
    
    # Tombol Analisis
    if st.button("Analisis Gambar"):
        with st.spinner('Sedang menganalisis dan membangun heatmap...'):
            # 1. Prediksi
            tensor_img = preprocess_image(img_array)
            prediction = model.predict(tensor_img)[0][0]
            
            threshold_pred = 0.3338
            label = "TBC" if prediction > threshold_pred else "NORMAL"
            confidence = prediction if label == "TBC" else 1 - prediction

            with col2:
                st.subheader(f"Hasil: {label}")
                st.write(f"Tingkat Keyakinan: {confidence:.2%}")
                
                if label == "TBC":
                    st.warning("⚠️ AI mendeteksi area mencurigakan pada paru-paru.")
                    
                    # 2. Jalankan Grad-CAM
                    heatmap = make_gradcam_heatmap(tensor_img, model)
                    
                    # 3. Tampilkan Hasil Heatmap dengan Masking
                    res_img = apply_mask_gradcam(img_array, heatmap, alpha=0.5, threshold=0.4)
                    st.image(res_img, caption="Lokasi Indikasi TBC (Heatmap)", use_container_width=True)
                else:
                    st.success("✅ Paru-paru terlihat normal.")