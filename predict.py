import pandas as pd
import pickle
import os

# Configuration
MODEL_FILE = "xgboost_model.pkl"

def load_model():
    if not os.path.exists(MODEL_FILE):
        raise FileNotFoundError(f"Model file '{MODEL_FILE}' not found. Please run your training script first.")
    with open(MODEL_FILE, "rb") as f:
        return pickle.load(f)

def preprocess_sample(sample, feature_columns):
    """
    Standardizes the input sample to match the model's training format.
    """
    processed = sample.copy()
    
    # 1. Map Yes/No to 1/0
    cat_cols = ["fever", "poor_feeding", "lethargy", "respiratory_difficulty", "tachypnoea", "apnoea"]
    for col in cat_cols:
        if col in processed:
            val = str(processed[col]).strip().lower()
            processed[col] = 1 if val == "yes" else 0

    # 2. Smart Unit Scaling
    # If user provides absolute counts (like 8000), scale to dataset units (8.0)
    for col in ["wbc", "neut_count", "platelet_count"]:
        if col in processed and processed[col] > 500:
            processed[col] /= 1000

    # 3. Create DataFrame and ensure correct column order
    df = pd.DataFrame([processed])
    
    # Fill any missing columns with 0 or a logical default if necessary
    for col in feature_columns:
        if col not in df.columns:
            df[col] = 0
            
    return df[feature_columns]

def main():
    # Load the model
    model = load_model()
    
    # Get the feature names the model expects
    feature_names = model.get_booster().feature_names

    # Define multiple test cases
    # Define 20 test cases from the actual dataset
    test_cases = [
    {
        "name": "Test Case 1 (Healthy Case)",
        "data": {
            "age_days": 2, "gest_age": 39.0, "weight": 3.0, "temperature": 39.8,
            "respiratory_rate": 48.0, "heart_rate": 140.0, "wbc": 28.3, "neut_count": 1.7,
            "platelet_count": 423.0, "fever": "Yes", "poor_feeding": "No",
            "lethargy": "No", "respiratory_difficulty": "Yes", "tachypnoea": "No", "apnoea": "No"
        }
    },
    {
        "name": "Test Case 2 (Healthy Case)",
        "data": {
            "age_days": 2, "gest_age": 37.0, "weight": 3.835, "temperature": 38.0,
            "respiratory_rate": 62.0, "heart_rate": 118.0, "wbc": 15.7, "neut_count": 1.7,
            "platelet_count": 197.0, "fever": "Yes", "poor_feeding": "Yes",
            "lethargy": "No", "respiratory_difficulty": "No", "tachypnoea": "No", "apnoea": "No"
        }
    },
    {
        "name": "Test Case 3 (Healthy Case)",
        "data": {
            "age_days": 2, "gest_age": 38.0, "weight": 4.46, "temperature": 39.8,
            "respiratory_rate": 64.0, "heart_rate": 140.0, "wbc": 13.15, "neut_count": 1.7,
            "platelet_count": 147.0, "fever": "Yes", "poor_feeding": "No",
            "lethargy": "No", "respiratory_difficulty": "No", "tachypnoea": "Yes", "apnoea": "No"
        }
    },
    {
        "name": "Test Case 4 (Healthy Case)",
        "data": {
            "age_days": 2, "gest_age": 42.0, "weight": 3.2, "temperature": 38.5,
            "respiratory_rate": 76.0, "heart_rate": 121.0, "wbc": 16.0, "neut_count": 1.7,
            "platelet_count": 223.0, "fever": "Yes", "poor_feeding": "Yes",
            "lethargy": "No", "respiratory_difficulty": "No", "tachypnoea": "No", "apnoea": "No"
        }
    },
    {
        "name": "Test Case 5 (Healthy Case)",
        "data": {
            "age_days": 2, "gest_age": 40.0, "weight": 2.6, "temperature": 37.9,
            "respiratory_rate": 62.0, "heart_rate": 142.0, "wbc": 17.1, "neut_count": 1.7,
            "platelet_count": 230.0, "fever": "Yes", "poor_feeding": "Yes",
            "lethargy": "No", "respiratory_difficulty": "No", "tachypnoea": "Yes", "apnoea": "No"
        }
    },
    {
        "name": "Test Case 6 (Healthy Case)",
        "data": {
            "age_days": 3, "gest_age": 39.0, "weight": 3.2, "temperature": 36.6,
            "respiratory_rate": 72.0, "heart_rate": 116.0, "wbc": 10.0, "neut_count": 6.08,
            "platelet_count": 209.0, "fever": "No", "poor_feeding": "No",
            "lethargy": "No", "respiratory_difficulty": "No", "tachypnoea": "No", "apnoea": "No"
        }
    },
    {
        "name": "Test Case 7 (Healthy Case)",
        "data": {
            "age_days": 0, "gest_age": 38.0, "weight": 4.5, "temperature": 37.2,
            "respiratory_rate": 36.0, "heart_rate": 160.0, "wbc": 19.3, "neut_count": 1.7,
            "platelet_count": 247.0, "fever": "No", "poor_feeding": "No",
            "lethargy": "No", "respiratory_difficulty": "No", "tachypnoea": "No", "apnoea": "No"
        }
    },
    {
        "name": "Test Case 8 (Healthy Case)",
        "data": {
            "age_days": 2, "gest_age": 37.0, "weight": 3.9, "temperature": 38.0,
            "respiratory_rate": 56.0, "heart_rate": 148.0, "wbc": 13.15, "neut_count": 1.7,
            "platelet_count": 147.0, "fever": "Yes", "poor_feeding": "No",
            "lethargy": "No", "respiratory_difficulty": "Yes", "tachypnoea": "No", "apnoea": "No"
        }
    },
    {
        "name": "Test Case 9 (Healthy Case)",
        "data": {
            "age_days": 1, "gest_age": 40.0, "weight": 2.48, "temperature": 38.0,
            "respiratory_rate": 56.0, "heart_rate": 128.0, "wbc": 13.15, "neut_count": 1.7,
            "platelet_count": 147.0, "fever": "Yes", "poor_feeding": "Yes",
            "lethargy": "No", "respiratory_difficulty": "No", "tachypnoea": "No", "apnoea": "No"
        }
    },
    {
        "name": "Test Case 10 (Healthy Case)",
        "data": {
            "age_days": 0, "gest_age": 37.0, "weight": 2.78, "temperature": 37.9,
            "respiratory_rate": 56.0, "heart_rate": 124.0, "wbc": 16.3, "neut_count": 1.7,
            "platelet_count": 479.0, "fever": "Yes", "poor_feeding": "Yes",
            "lethargy": "Yes", "respiratory_difficulty": "No", "tachypnoea": "No", "apnoea": "No"
        }
    },
    {
        "name": "Test Case 11 (Sepsis Case)",
        "data": {
            "age_days": 2, "gest_age": 40.0, "weight": 3.1, "temperature": 38.8,
            "respiratory_rate": 50.0, "heart_rate": 215.0, "wbc": 3.6, "neut_count": 1.7,
            "platelet_count": 18.0, "fever": "Yes", "poor_feeding": "Yes",
            "lethargy": "Yes", "respiratory_difficulty": "Yes", "tachypnoea": "Yes", "apnoea": "No"
        }
    },
    {
        "name": "Test Case 12 (Sepsis Case)",
        "data": {
            "age_days": 2, "gest_age": 37.0, "weight": 2.4, "temperature": 38.4,
            "respiratory_rate": 52.0, "heart_rate": 158.0, "wbc": 31.53, "neut_count": 14.98,
            "platelet_count": 114.0, "fever": "Yes", "poor_feeding": "Yes",
            "lethargy": "No", "respiratory_difficulty": "No", "tachypnoea": "Yes", "apnoea": "No"
        }
    },
    {
        "name": "Test Case 13 (Sepsis Case)",
        "data": {
            "age_days": 1, "gest_age": 38.0, "weight": 2.7, "temperature": 39.7,
            "respiratory_rate": 82.0, "heart_rate": 152.0, "wbc": 4.99, "neut_count": 1.65,
            "platelet_count": 260.0, "fever": "Yes", "poor_feeding": "Yes",
            "lethargy": "No", "respiratory_difficulty": "No", "tachypnoea": "Yes", "apnoea": "No"
        }
    },
    {
        "name": "Test Case 14 (Sepsis Case)",
        "data": {
            "age_days": 2, "gest_age": 40.0, "weight": 3.0, "temperature": 40.0,
            "respiratory_rate": 62.0, "heart_rate": 162.0, "wbc": 4.75, "neut_count": 1.35,
            "platelet_count": 147.0, "fever": "Yes", "poor_feeding": "Yes",
            "lethargy": "No", "respiratory_difficulty": "Yes", "tachypnoea": "Yes", "apnoea": "No"
        }
    },
    {
        "name": "Test Case 15 (Sepsis Case)",
        "data": {
            "age_days": 1, "gest_age": 40.0, "weight": 3.0, "temperature": 39.0,
            "respiratory_rate": 40.0, "heart_rate": 200.0, "wbc": 30.8, "neut_count": 2.3,
            "platelet_count": 144.0, "fever": "Yes", "poor_feeding": "Yes",
            "lethargy": "No", "respiratory_difficulty": "Yes", "tachypnoea": "No", "apnoea": "Yes"
        }
    },
    {
        "name": "Test Case 16 (Sepsis Case)",
        "data": {
            "age_days": 1, "gest_age": 39.0, "weight": 2.5, "temperature": 38.3,
            "respiratory_rate": 66.0, "heart_rate": 162.0, "wbc": 15.0, "neut_count": 1.72,
            "platelet_count": 83.0, "fever": "Yes", "poor_feeding": "Yes",
            "lethargy": "No", "respiratory_difficulty": "No", "tachypnoea": "Yes", "apnoea": "No"
        }
    },
    {
        "name": "Test Case 17 (Sepsis Case)",
        "data": {
            "age_days": 1, "gest_age": 38.0, "weight": 2.49, "temperature": 41.7,
            "respiratory_rate": 55.0, "heart_rate": 228.0, "wbc": 18.0, "neut_count": 1.68,
            "platelet_count": 412.0, "fever": "Yes", "poor_feeding": "Yes",
            "lethargy": "No", "respiratory_difficulty": "Yes", "tachypnoea": "No", "apnoea": "Yes"
        }
    },
    {
        "name": "Test Case 18 (Sepsis Case)",
        "data": {
            "age_days": 1, "gest_age": 42.0, "weight": 2.5, "temperature": 38.3,
            "respiratory_rate": 52.0, "heart_rate": 145.0, "wbc": 4.65, "neut_count": 2.89,
            "platelet_count": 147.0, "fever": "Yes", "poor_feeding": "Yes",
            "lethargy": "Yes", "respiratory_difficulty": "No", "tachypnoea": "No", "apnoea": "No"
        }
    },
    {
        "name": "Test Case 19 (Sepsis Case)",
        "data": {
            "age_days": 3, "gest_age": 42.0, "weight": 3.77, "temperature": 37.9,
            "respiratory_rate": 82.0, "heart_rate": 161.0, "wbc": 4.0, "neut_count": 1.7,
            "platelet_count": 582.0, "fever": "Yes", "poor_feeding": "Yes",
            "lethargy": "Yes", "respiratory_difficulty": "No", "tachypnoea": "No", "apnoea": "No"
        }
    },
    {
        "name": "Test Case 20 (Sepsis Case)",
        "data": {
            "age_days": 2, "gest_age": 39.0, "weight": 3.33, "temperature": 39.6,
            "respiratory_rate": 67.0, "heart_rate": 144.0, "wbc": 9.2, "neut_count": 1.7,
            "platelet_count": 113.0, "fever": "Yes", "poor_feeding": "Yes",
            "lethargy": "No", "respiratory_difficulty": "Yes", "tachypnoea": "Yes", "apnoea": "No"
        }
    }
]

    print(f"{'Test Case Name':<40} | {'Risk Prob':<10} | {'Prediction'}")
    print("-" * 70)

    for case in test_cases:
        input_df = preprocess_sample(case["data"], feature_names)
        
        # Get probability and prediction
        proba = model.predict_proba(input_df)[0][1]
        pred = model.predict(input_df)[0]
        
        result_text = "SEPSIS (1)" if pred == 1 else "NO SEPSIS (0)"
        print(f"{case['name']:<40} | {proba:.3f}      | {result_text}")

if __name__ == "__main__":
    main()