import streamlit as st
import sys
from pathlib import Path
import shap
import matplotlib.pyplot as plt
import numpy as np

# Add the src directory to the Python path
src_path = Path(__file__).parents[1] / "src"
sys.path.append(str(src_path))

from model import predict_crop, load_model
from nlg import generate_nlg

# Page configuration
st.set_page_config(
    page_title="Sistem Rekomendasi Tanaman",
    page_icon="🌱",
    layout="wide"
)

# Load model and create explainer
@st.cache_resource
def load_model_and_explainer():
    model, scaler, le = load_model()
    explainer = shap.TreeExplainer(model)
    return model, scaler, le, explainer

model, scaler, le, explainer = load_model_and_explainer()

# App title and description
st.title("🌱 Sistem Rekomendasi Tanaman")
st.subheader("Masukkan parameter tanah dan lingkungan untuk mendapatkan rekomendasi tanaman.")
st.caption("Model memprediksi tanaman paling cocok berdasarkan N, P, K, suhu, kelembapan, pH, dan curah hujan.")

# Input form
with st.form("crop_form"):
    col1, col2 = st.columns([1, 1])
    
    with col1:
        N = st.number_input("Nitrogen (N)", min_value=0, max_value=200, value=90, help="Kandungan nitrogen dalam tanah")
        P = st.number_input("Fosfor (P)", min_value=0, max_value=200, value=42, help="Kandungan fosfor dalam tanah")
        K = st.number_input("Kalium (K)", min_value=0, max_value=200, value=43, help="Kandungan kalium dalam tanah")
        temperature = st.number_input("Suhu (°C)", min_value=0.0, max_value=50.0, value=20.88, step=0.01, help="Suhu lingkungan")
    
    with col2:
        humidity = st.number_input("Kelembapan (%)", min_value=0.0, max_value=100.0, value=82.00, step=0.01, help="Kelembapan udara")
        ph = st.number_input("pH", min_value=0.0, max_value=14.0, value=6.50, step=0.01, help="Tingkat keasaman tanah")
        rainfall = st.number_input("Curah Hujan (mm)", min_value=0.0, max_value=500.0, value=202.94, step=0.01, help="Curah hujan per tahun")
    
    submitted = st.form_submit_button("Rekomendasikan Tanaman")

# Handle form submission
if submitted:
    # Prepare input dictionary
    feature_dict = {
        "N": N,
        "P": P,
        "K": K,
        "temperature": temperature,
        "humidity": humidity,
        "ph": ph,
        "rainfall": rainfall
    }
    
    # Make prediction
    try:
        label, probability = predict_crop(feature_dict)
        # Translate crop label to Indonesian
        translation_map = {
            "rice": "beras",
            "maize": "jagung",
            "cotton": "kapas",
            "mango": "mangga",
            "apple": "apel",
            "banana": "pisang",
            "blackgram": "kacang hitam",
            "chickpea": "kacang garbanzo",
            "coconut": "kelapa",
            "coffee": "kopi",
            "grapes": "anggur",
            "jute": "goni",
            "kidneybeans": "kacang merah",
            "lentil": "lentil",
            "mothbeans": "kacang bendi",
            "mungbean": "kacang hijau",
            "muskmelon": "melon",
            "orange": "jeruk",
            "papaya": "pepaya",
            "pigeonpeas": "kacang kapri",
            "pomegranate": "delima",
            "watermelon": "semangka",
            "blackgram": "kacang hitam",
        }
        label_id = translation_map.get(label, label)
        # Display result with Indonesian label
        st.success(f"**Tanaman yang direkomendasikan:** {label_id.capitalize()}")
        st.info(f"**Kepercayaan:** {probability:.2%}")
        
        # Prepare input for SHAP explanation
        feature_order = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
        features = [feature_dict[feat] for feat in feature_order]
        X = np.array([features])
        X_scaled = scaler.transform(X)
        
        # Get prediction class index
        pred_encoded = model.predict(X_scaled)[0]
        
        # Calculate SHAP values
        shap_values = explainer.shap_values(X_scaled)
        # For multi-class, shap_values is a list of arrays (one per class)
        # We want the SHAP values for the predicted class
        if isinstance(shap_values, list):
            shap_vals = shap_values[pred_encoded][0]  # First (and only) instance
        else:
            # Newer SHAP versions might return array with shape (n_samples, n_features, n_classes)
            shap_vals = shap_values[0, :, pred_encoded]
        
        # ================= NLG EXPLANATION =================
        st.subheader("🤖 Penjelasan Rekomendasi")
        nlg = generate_nlg(
            feature_dict,
            label_id,
            probability,
            shap_vals,
            feature_order=feature_order,
        )
        st.markdown(nlg["text"])
        # ====================================================
        
        st.subheader("Penjelasan SHAP")
        st.write("Grafik ini menunjukkan seberapa besar kontribusi setiap faktor terhadap prediksi. "
                 "Batang merah meningkatkan probabilitas prediksi, batang biru menurunkannya. "
                 "Lebar batang menunjukkan besarnya pengaruh.")
        
        # Create horizontal bar chart
        fig, ax = plt.subplots(figsize=(10, 6))
        sorted_idx = np.argsort(np.abs(shap_vals))
        pos = np.arange(len(sorted_idx))
        bars = ax.barh(pos, shap_vals[sorted_idx], align='center')
        for i, v in enumerate(shap_vals[sorted_idx]):
            if v < 0:
                bars[i].set_color('blue')
            else:
                bars[i].set_color('red')
        ax.set_yticks(pos)
        ax.set_yticklabels([feature_order[i] for i in sorted_idx])
        ax.set_xlabel("Nilai SHAP (dampak pada keluaran model)")
        ax.set_title(f"Nilai SHAP untuk prediksi '{label_id}'")
        ax.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
        plt.tight_layout()
        st.pyplot(fig)
        
        base_value = explainer.expected_value[pred_encoded]
        st.write(f"**Nilai dasar** (rata-rata keluaran model untuk kelas '{label_id}'): {base_value:.4f}")
        st.write(f"**Jumlah nilai SHAP**: {np.sum(shap_vals):.4f}")
        st.write(f"**Keluaran model**: {base_value + np.sum(shap_vals):.4f}")
        
        with st.expander("Lihat detail input"):
            st.write(feature_dict)
            
    except Exception as e:
        st.error(f"Terjadi kesalahan saat melakukan prediksi: {str(e)}")

# Footer
st.markdown("---")
st.markdown("""
    <div style='text-align: center'>
        <p>Dibangun dengan Streamlit, XGBoost, dan SHAP</p>
    </div>
""", unsafe_allow_html=True)