"""
Generate synthetic financial transaction data for anomaly detection.
Mimics real audit data patterns from banking/insurance domains.
"""
import numpy as np
import pandas as pd
import os

np.random.seed(42)


def generate_transactions(n_normal: int = 2000, n_anomaly: int = 80) -> pd.DataFrame:
    n = n_normal + n_anomaly

    # Normal transactions
    normal = pd.DataFrame({
        "transaction_id": range(1, n_normal + 1),
        "amount": np.random.lognormal(mean=6.5, sigma=1.0, size=n_normal),
        "hour_of_day": np.random.choice(
            range(8, 18), size=n_normal,  # Business hours
            p=[0.05, 0.08, 0.12, 0.15, 0.15, 0.12, 0.1, 0.08, 0.07, 0.08],
        ),
        "day_of_week": np.random.choice(range(5), size=n_normal),  # Weekdays
        "vendor_frequency": np.random.randint(10, 200, size=n_normal),
        "dept_code": np.random.randint(1, 25, size=n_normal),
        "transaction_type": np.random.choice(
            ["PAYMENT", "TRANSFER", "REFUND", "PURCHASE"],
            size=n_normal,
            p=[0.45, 0.25, 0.15, 0.15],
        ),
        "is_anomaly": 0,
        "anomaly_type": "normal",
    })

    # Anomalous transactions (5 types)
    n_each = n_anomaly // 5
    anomalies = []

    # Type 1: Unusually large amounts (potential fraud)
    a1 = normal.sample(n_each).copy()
    a1["amount"] *= np.random.uniform(15, 60, n_each)
    a1["is_anomaly"] = 1
    a1["anomaly_type"] = "large_amount"
    anomalies.append(a1)

    # Type 2: After-hours transactions
    a2 = normal.sample(n_each).copy()
    a2["hour_of_day"] = np.random.choice([0, 1, 2, 3, 22, 23], size=n_each)
    a2["is_anomaly"] = 1
    a2["anomaly_type"] = "after_hours"
    anomalies.append(a2)

    # Type 3: Weekend high-value transactions
    a3 = normal.sample(n_each).copy()
    a3["day_of_week"] = np.random.choice([5, 6], size=n_each)
    a3["amount"] *= np.random.uniform(5, 20, n_each)
    a3["is_anomaly"] = 1
    a3["anomaly_type"] = "weekend_high_value"
    anomalies.append(a3)

    # Type 4: Unknown vendor (low frequency)
    a4 = normal.sample(n_each).copy()
    a4["vendor_frequency"] = np.random.randint(1, 3, n_each)
    a4["amount"] *= np.random.uniform(3, 10, n_each)
    a4["is_anomaly"] = 1
    a4["anomaly_type"] = "unknown_vendor"
    anomalies.append(a4)

    # Type 5: Duplicate-like (same dept, high amount, off hours)
    a5 = normal.sample(n_each).copy()
    a5["amount"] *= np.random.uniform(8, 25, n_each)
    a5["hour_of_day"] = np.random.choice([1, 2, 3], size=n_each)
    a5["vendor_frequency"] = np.random.randint(1, 5, n_each)
    a5["is_anomaly"] = 1
    a5["anomaly_type"] = "suspicious_pattern"
    anomalies.append(a5)

    anomaly_df = pd.concat(anomalies, ignore_index=True)
    anomaly_df["transaction_id"] = range(n_normal + 1, n_normal + 1 + len(anomaly_df))

    df = pd.concat([normal, anomaly_df], ignore_index=True)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    os.makedirs("data", exist_ok=True)
    df.to_csv("data/transactions.csv", index=False)
    print(f"[Data] Generated {len(normal)} normal + {len(anomaly_df)} anomalous transactions")
    print(f"[Data] Saved to data/transactions.csv")
    return df


if __name__ == "__main__":
    df = generate_transactions()
    print(df.groupby("anomaly_type").size())
