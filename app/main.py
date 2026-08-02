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
    page_title="Crop Recommendation System",
    page_icon="🌱",
    layout="centered"
)

# Load model and create explainer
@st.cache_resource
def load_model_and_explainer():
    model, scaler, le = load_model()
    explainer = shap.TreeExplainer(model)
    return model, scaler, le, explainer

model, scaler, le, explainer = load_model_and_explainer()

# App title and description
st.title("🌱 Crop Recommendation System")
st.markdown("""
    Enter the soil and environmental parameters to get a crop recommendation.
    The model predicts the most suitable crop based on N, P, K, temperature, humidity, pH, and rainfall.
""")

# Input form
with st.form("crop_prediction_form"):
    col1, col2 = st.columns(2)
    
    with col1:
        N = st.number_input("Nitrogen (N)", min_value=0, max_value=200, value=90)
        P = st.number_input("Phosphorus (P)", min_value=0, max_value=200, value=42)
        K = st.number_input("Potassium (K)", min_value=0, max_value=200, value=43)
        temperature = st.number_input("Temperature (°C)", min_value=0.0, max_value=50.0, value=20.88, step=0.01)
    
    with col2:
        humidity = st.number_input("Humidity (%)", min_value=0.0, max_value=100.0, value=82.00, step=0.01)
        ph = st.number_input("pH", min_value=0.0, max_value=14.0, value=6.50, step=0.01)
        rainfall = st.number_input("Rainfall (mm)", min_value=0.0, max_value=500.0, value=202.94, step=0.01)
    
    submitted = st.form_submit_button("Predict Crop")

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
        
        # Display result
        st.success(f"**Recommended Crop:** {label.capitalize()}")
        st.info(f"**Confidence:** {probability:.2%}")
        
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
        st.subheader("🤖 Recommendation Explanation")
        nlg = generate_nlg(
            feature_dict,
            label,
            probability,
            shap_vals,
            feature_order=feature_order,
        )
        st.markdown(nlg["text"])
        # ====================================================
        
        # SHAP explanation
        st.subheader("SHAP Explanation")
        st.write("""This plot shows how each feature contributes to the prediction. 
        Red bars increase the predicted probability, blue bars decrease it. 
        The width indicates the magnitude of the effect.""")
        
        # Create horizontal bar chart
        fig, ax = plt.subplots(figsize=(10, 6))
        # Sort by absolute SHAP value for better visualization
        sorted_idx = np.argsort(np.abs(shap_vals))
        pos = np.arange(len(sorted_idx))
        bars = ax.barh(pos, shap_vals[sorted_idx], align='center')
        # Color positive values red, negative blue
        for i, v in enumerate(shap_vals[sorted_idx]):
            if v < 0:
                bars[i].set_color('blue')
            else:
                bars[i].set_color('red')
        ax.set_yticks(pos)
        ax.set_yticklabels([feature_order[i] for i in sorted_idx])
        ax.set_xlabel("SHAP value (impact on model output)")
        ax.set_title(f"SHAP values for predicting '{label}'")
        ax.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
        plt.tight_layout()
        st.pyplot(fig)
        
        # Show base value and prediction details
        base_value = explainer.expected_value[pred_encoded]
        st.write(f"**Base value** (average model output for class '{label}'): {base_value:.4f}")
        st.write(f"**Sum of SHAP values**: {np.sum(shap_vals):.4f}")
        st.write(f"**Model output**: {base_value + np.sum(shap_vals):.4f}")
        
        # Show input summary
        with st.expander("See input details"):
            st.write(feature_dict)
            
    except Exception as e:
        st.error(f"An error occurred during prediction: {str(e)}")

# Footer
st.markdown("---")
st.markdown("""
    <div style='text-align: center'>
        <p>Built with Streamlit, XGBoost, and SHAP</p>
    </div>
""", unsafe_allow_html=True)