"""
Train anomaly detection models on financial transaction data.
Uses Isolation Forest (unsupervised) + XGBoost (supervised).
"""
import numpy as np
import pandas as pd
import joblib
import os
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, precision_recall_curve, f1_score
)
from xgboost import XGBClassifier
from data_generator import generate_transactions


FEATURES = [
    "amount", "hour_of_day", "day_of_week",
    "vendor_frequency", "dept_code",
    "amount_log", "is_weekend", "is_business_hours",
]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived features that help catch anomalies."""
    df = df.copy()
    df["amount_log"] = np.log1p(df["amount"])
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["is_business_hours"] = (
        (df["hour_of_day"] >= 8) & (df["hour_of_day"] <= 18)
    ).astype(int)
    return df


def train_isolation_forest(X: np.ndarray, contamination: float = 0.04):
    """Unsupervised anomaly detection — no labels needed."""
    print("[IF] Training Isolation Forest...")
    model = IsolationForest(
        n_estimators=200,
        contamination=contamination,
        max_features=0.8,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X)
    print("[IF] Training complete.")
    return model


def train_xgboost(X_train, y_train, X_test, y_test):
    """Supervised classifier — uses anomaly labels."""
    print("[XGB] Training XGBoost classifier...")
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

    model = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,  # Handle class imbalance
        use_label_encoder=False,
        eval_metric="aucpr",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=False,
    )

    preds = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, proba)
    f1 = f1_score(y_test, preds)

    print(f"[XGB] AUC-ROC: {auc:.4f} | F1: {f1:.4f}")
    print(classification_report(y_test, preds, target_names=["Normal", "Anomaly"]))
    return model


def main():
    # Load or generate data
    if not os.path.exists("data/transactions.csv"):
        df = generate_transactions()
    else:
        df = pd.read_csv("data/transactions.csv")
        print(f"[Data] Loaded {len(df)} transactions from disk.")

    df = engineer_features(df)
    X = df[FEATURES].values
    y = df["is_anomaly"].values

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Split for supervised model
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, stratify=y, random_state=42
    )

    # Train both models
    iso_model = train_isolation_forest(X_scaled)
    xgb_model = train_xgboost(X_train, y_train, X_test, y_test)

    # Save models
    os.makedirs("models", exist_ok=True)
    joblib.dump(iso_model, "models/isolation_forest.pkl")
    joblib.dump(xgb_model, "models/xgboost_classifier.pkl")
    joblib.dump(scaler, "models/scaler.pkl")
    joblib.dump(FEATURES, "models/features.pkl")
    print("[Save] All models saved to models/")


if __name__ == "__main__":
    main()
