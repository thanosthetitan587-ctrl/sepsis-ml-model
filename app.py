from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import pickle
import os
import numpy as np  # Added for math functions

app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": "*"}})

# 1. Load the model
MODEL_FILE = "xgboost_model.pkl"
try:
    with open(MODEL_FILE, "rb") as f:
        model = pickle.load(f)
    feature_names = model.get_booster().feature_names
except Exception as e:
    print(f"Error loading model: {e}")
    model = None
    feature_names = []

def calibrate_probability(prob):
    """
    Apply Temperature Scaling to soften the model's confidence.
    This pulls extreme values (0.01/0.99) toward the middle (0.4-0.6).
    """
    if prob <= 0 or prob >= 1:
        return prob
    
    # Temperature > 1 makes the distribution 'flatter' (less extreme)
    # 2.5 is a good value for a very 'opinionated' model
    temperature = 2.5
    
    # Logit transform -> scale by temperature -> sigmoid transform
    logit = np.log(prob / (1 - prob))
    softened_prob = 1 / (1 + np.exp(-logit / temperature))
    
    return float(softened_prob)

def normalize_payload(data):
    mapping = {
        "age_days": "age_days", "ageDays": "age_days",
        "gest_age": "gest_age", "gestAgeWeeks": "gest_age",
        "weight": "weight", "weightKg": "weight",
        "temperature": "temperature", "temperatureC": "temperature",
        "respiratory_rate": "respiratory_rate",
        "heart_rate": "heart_rate", "heartRate": "heart_rate",
        "fever": "fever",
        "poor_feeding": "poor_feeding", "poorFeeding": "poor_feeding",
        "lethargy": "lethargy",
        "respiratory_difficulty": "respiratory_difficulty", "respiratoryDifficulty": "respiratory_difficulty",
        "tachypnoea": "tachypnoea",
        "apnoea": "apnoea",
        "wbc": "wbc",
        "neut_count": "neut_count", "neutCount": "neut_count",
        "platelet_count": "platelet_count", "plateletCount": "platelet_count"
    }

    defaults = {
        "respiratory_rate": 45.0,
        "wbc": 12.0,
        "neut_count": 2.0,
        "platelet_count": 250.0,
        "tachypnoea": 0,
        "apnoea": 0
    }

    processed = {}
    for feat in feature_names:
        processed[feat] = defaults.get(feat, 0)

    for key, value in data.items():
        if key in mapping:
            target = mapping[key]
            if isinstance(value, bool):
                processed[target] = 1 if value else 0
            elif isinstance(value, str) and value.lower() in ["yes", "no"]:
                processed[target] = 1 if value.lower() == "yes" else 0
            elif value is None:
                continue
            else:
                try:
                    processed[target] = float(value)
                except:
                    processed[target] = 0

    for col in ["wbc", "neut_count", "platelet_count"]:
        if processed.get(col) and processed[col] > 500:
            processed[col] = processed[col] / 1000

    return processed

@app.route('/predict', methods=['POST'])
def predict():
    if not model:
        return jsonify({"error": "Model not loaded on server"}), 500

    try:
        raw_data = request.get_json()
        if not raw_data:
            return jsonify({"error": "No JSON payload received"}), 400

        final_input = normalize_payload(raw_data)
        input_df = pd.DataFrame([final_input])[feature_names]
        
        raw_proba = float(model.predict_proba(input_df)[0][1])
        
        # APPLY CALIBRATION HERE
        calibrated_proba = calibrate_probability(raw_proba)
        
        # Prediction class remains based on the 0.5 threshold of the calibrated proba
        prediction = 1 if calibrated_proba >= 0.5 else 0

        return jsonify({
            "sepsis_risk_probability": calibrated_proba,
            "predicted_class": prediction,
            "debug_raw_proba": raw_proba  # Useful for you to see the difference
        })

    except Exception as e:
        print(f"Prediction Error: {str(e)}")
        return jsonify({"error": "Internal server error during prediction"}), 500

@app.route('/health', methods=['GET'])
def health():
    return jsonify({"status": "healthy", "model_loaded": model is not None})

if __name__ == '__main__':
    port = int(os.environ.get("PORT", 10000))
    app.run(host='0.0.0.0', port=port)