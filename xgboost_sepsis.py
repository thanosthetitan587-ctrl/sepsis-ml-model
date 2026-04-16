import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import pickle
import os

# Configuration
INPUT_FILE = "neonatal_diseases_babyguard_dataset.csv"
MODEL_FILE = "xgboost_model.pkl"

def main():
    # 1. Load data
    df = pd.read_csv(INPUT_FILE)

    # 2. Preprocessing
    cat_cols = ["fever", "poor_feeding", "lethargy", "respiratory_difficulty", "tachypnoea", "apnoea"]
    for col in cat_cols:
        df[col] = df[col].astype(str).str.strip().str.lower().map({"yes": 1, "no": 0})

    X = df.drop(columns=["neonatal_sepsis"])
    y = df["neonatal_sepsis"].astype(int)

    # Calculate scale_pos_weight (Negative / Positive)
    # Since Positive is the majority, we set a weight < 1 to balance the minority (0)
    count_neg = len(y[y == 0])
    count_pos = len(y[y == 1])
    ratio = count_neg / count_pos  # Approx 0.27

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # 3. Model Training with Class Balancing
    model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.05,
        scale_pos_weight=ratio, # THIS FIXES THE IMBALANCE
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        eval_metric='logloss'
    )

    model.fit(X_train, y_train)

    # 4. Save model
    with open(MODEL_FILE, "wb") as f:
        pickle.dump(model, f)
    print(f"Model saved. Test Accuracy: {accuracy_score(y_test, model.predict(X_test)):.4f}")

    # 5. Prediction with Unit Safety
    # IMPORTANT: If your input matches the CSV (e.g. 16.3), DON'T divide by 1000.
    # If your input is the full count (e.g. 16300), DO divide by 1000.
    
    sample = {
        "age_days": 0,
        "gest_age": 37,
        "weight": 2.78,
        "temperature": 37.9,
        "respiratory_rate": 56,
        "heart_rate": 124,
        "wbc": 16.3,            # Copying value directly from CSV (No Sepsis case)
        "neut_count": 1.7,
        "platelet_count": 479.0,
        "fever": "yes",                
        "poor_feeding": "yes",
        "lethargy": "yes",
        "respiratory_difficulty": "no",
        "tachypnoea": "no",
        "apnoea": "no",
    }

    processed = sample.copy()
    for col in cat_cols:
        processed[col] = 1 if processed[col].lower() == "yes" else 0
    
    # logic: if the user enters a large number like 8000, scale it down to 8.0
    # if they enter 8.0, leave it alone.
    for col in ["wbc", "neut_count", "platelet_count"]:
        if processed[col] > 500: # Threshold to detect "full counts"
            processed[col] /= 1000

    sample_df = pd.DataFrame([processed])[X.columns]
    proba = model.predict_proba(sample_df)[0][1]
    pred = model.predict(sample_df)[0]

    print(f"\nPredicted sepsis risk (probability): {proba:.3f}")
    print(f"Predicted class (0 = no sepsis, 1 = sepsis): {pred}")

if __name__ == "__main__":
    main()