import os
import joblib
import numpy as np
from sklearn.ensemble import IsolationForest
from config import MODEL_PATH


def train_and_save():
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    rng = np.random.RandomState(42)

    X_normal = np.column_stack([
        rng.normal(loc=6.0, scale=2.5, size=2000).clip(0.5, 14.0),
        rng.normal(loc=2.0, scale=1.0, size=2000).clip(0.1, 5.5),
        rng.normal(loc=0.6, scale=0.25, size=2000).clip(0.05, 1.2),
        rng.randint(0, 4, size=2000),
        rng.randint(-1, 2, size=2000),
    ])

    iso_forest = IsolationForest(
        n_estimators=150,
        max_samples="auto",
        contamination=0.04,
        random_state=42,
    )
    iso_forest.fit(X_normal)
    joblib.dump(iso_forest, MODEL_PATH)
    print(f"Isolation Forest model saved successfully to {MODEL_PATH}")


if __name__ == "__main__":
    train_and_save()
