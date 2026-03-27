"""
Inference module — detect anomalies in new transaction data.
"""
import numpy as np
import pandas as pd
import joblib
import os


def load_models():
    """Load all trained models from disk."""
    required = [
        "models/isolation_forest.pkl",
        "models/xgboost_classifier.pkl",
        "models/scaler.pkl",
        "models/features.pkl",
    ]
    for path in required:
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Model not found: {path}\n"
                "Please run `python train_model.py` first."
            )

    return {
        "iso": joblib.load("models/isolation_forest.pkl"),
        "xgb": joblib.load("models/xgboost_classifier.pkl"),
        "scaler": joblib.load("models/scaler.pkl"),
        "features": joblib.load("models/features.pkl"),
    }


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["amount_log"] = np.log1p(df["amount"])
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["is_business_hours"] = (
        (df["hour_of_day"] >= 8) & (df["hour_of_day"] <= 18)
    ).astype(int)
    return df


def detect(df: pd.DataFrame, models: dict, threshold: float = 0.5) -> pd.DataFrame:
    """
    Run anomaly detection on a DataFrame.
    Returns the original DataFrame with added columns:
        - iso_score: Isolation Forest anomaly score (lower = more anomalous)
        - iso_flag: 1 if IF flagged as anomaly
        - xgb_proba: XGBoost probability of being anomaly
        - xgb_flag: 1 if XGBoost probability > threshold
        - ensemble_flag: 1 if EITHER model flags it
        - risk_level: HIGH / MEDIUM / LOW
    """
    df = engineer_features(df)
    features = models["features"]
    X = df[features].values
    X_scaled = models["scaler"].transform(X)

    # Isolation Forest (−1 = anomaly, 1 = normal → convert to 0/1)
    iso_raw = models["iso"].decision_function(X_scaled)
    iso_pred = models["iso"].predict(X_scaled)
    df["iso_score"] = iso_raw
    df["iso_flag"] = (iso_pred == -1).astype(int)

    # XGBoost
    xgb_proba = models["xgb"].predict_proba(X_scaled)[:, 1]
    df["xgb_proba"] = xgb_proba
    df["xgb_flag"] = (xgb_proba >= threshold).astype(int)

    # Ensemble: flagged by at least one model
    df["ensemble_flag"] = ((df["iso_flag"] == 1) | (df["xgb_flag"] == 1)).astype(int)

    # Risk level
    def risk(row):
        if row["xgb_proba"] >= 0.7 or (row["iso_flag"] == 1 and row["xgb_flag"] == 1):
            return "HIGH"
        elif row["ensemble_flag"] == 1:
            return "MEDIUM"
        return "LOW"

    df["risk_level"] = df.apply(risk, axis=1)
    return df
