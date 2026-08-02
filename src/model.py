import joblib
from pathlib import Path
import numpy as np
from xgboost import XGBClassifier

MODEL_DIR = Path(__file__).parents[1] / "model"

def load_model():
    """
    Load the trained XGBoost model, scaler, and label encoder.
    Returns:
        model (XGBClassifier): Trained model.
        scaler (StandardScaler): Fitted scaler.
        label_encoder (LabelEncoder): Fitted label encoder.
    """
    model_path = MODEL_DIR / "xgb_model.json"
    scaler_path = MODEL_DIR / "scaler.pkl"
    le_path = MODEL_DIR / "label_encoder.pkl"
    
    # Load model
    model = XGBClassifier()
    model.load_model(model_path)
    
    # Load scaler and label encoder with joblib
    scaler = joblib.load(scaler_path)
    label_encoder = joblib.load(le_path)
    
    return model, scaler, label_encoder

def predict_crop(feature_dict):
    """
    Predict crop suitability based on input features.
    Args:
        feature_dict (dict): Dictionary with keys N, P, K, temperature, humidity, ph, rainfall.
    Returns:
        prediction (str): Predicted crop label.
        probability (float): Probability of predicted class.
    """
    model, scaler, le = load_model()
    
    # Ensure feature order matches training
    feature_order = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
    features = [feature_dict[feat] for feat in feature_order]
    X = np.array([features])
    
    # Scale
    X_scaled = scaler.transform(X)
    
    # Predict
    pred_encoded = model.predict(X_scaled)[0]
    pred_proba = model.predict_proba(X_scaled).max()
    
    # Decode label
    prediction = le.inverse_transform([pred_encoded])[0]
    
    return prediction, float(pred_proba)

if __name__ == "__main__":
    # Example usage
    example = {
        "N": 90,
        "P": 42,
        "K": 43,
        "temperature": 20.87974371,
        "humidity": 82.00274423,
        "ph": 6.502985292000001,
        "rainfall": 202.9355362
    }
    label, prob = predict_crop(example)
    print(f"Predicted crop: {label} (probability: {prob:.4f})")
