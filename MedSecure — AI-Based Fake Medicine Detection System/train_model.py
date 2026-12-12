import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


def generate_synthetic_dataset(n_samples: int = 2000, random_state: int = 42) -> pd.DataFrame:
    """
    Generates realistic pharmaceutical packaging & verification features
    for Genuine (0) vs. Counterfeit/Fake (1) medicine classification.
    """
    rng = np.random.default_rng(random_state)
    n_genuine = n_samples // 2
    n_fake = n_samples - n_genuine

    # Genuine medicine feature distributions
    genuine_data = {
        "hologram_reflectance_score": rng.normal(0.88, 0.06, n_genuine).clip(0.5, 1.0),
        "print_sharpness_dpi": rng.normal(600, 25, n_genuine).clip(450, 720),
        "color_delta_e": rng.normal(1.8, 0.7, n_genuine).clip(0.1, 5.0),
        "qr_cryptographic_valid": rng.choice([1, 0], size=n_genuine, p=[0.98, 0.02]),
        "batch_checksum_valid": rng.choice([1, 0], size=n_genuine, p=[0.99, 0.01]),
        "packaging_weight_mg": rng.normal(420, 4, n_genuine),
        "is_counterfeit": np.zeros(n_genuine, dtype=int),
    }

    # Counterfeit medicine feature distributions
    fake_data = {
        "hologram_reflectance_score": rng.normal(0.45, 0.15, n_fake).clip(0.05, 0.85),
        "print_sharpness_dpi": rng.normal(340, 70, n_fake).clip(150, 560),
        "color_delta_e": rng.normal(6.5, 2.1, n_fake).clip(1.5, 15.0),
        "qr_cryptographic_valid": rng.choice([1, 0], size=n_fake, p=[0.18, 0.82]),
        "batch_checksum_valid": rng.choice([1, 0], size=n_fake, p=[0.22, 0.78]),
        "packaging_weight_mg": rng.normal(395, 18, n_fake),
        "is_counterfeit": np.ones(n_fake, dtype=int),
    }

    df = pd.concat([pd.DataFrame(genuine_data), pd.DataFrame(fake_data)], ignore_index=True)
    return df.sample(frac=1.0, random_state=random_state).reset_index(drop=True)


def train_and_save_model(model_path: str = "medsecure_model.joblib") -> None:
    print("[INFO] Generating pharmaceutical verification dataset...")
    df = generate_synthetic_dataset(n_samples=2500)
    df.to_csv("sample_medicine_data.csv", index=False)

    X = df.drop(columns=["is_counterfeit"])
    y = df["is_counterfeit"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", RandomForestClassifier(
            n_estimators=150,
            max_depth=10,
            random_state=42,
            n_jobs=-1
        )),
    ])

    print("[INFO] Training Random Forest classifier...")
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print(f"\n[RESULT] Test Accuracy: {acc * 100:.2f}%")
    print("\n[RESULT] Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["Genuine", "Counterfeit"]))
    print("[RESULT] Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    joblib.dump(pipeline, model_path)
    print(f"\n[INFO] Trained model saved to '{model_path}'.")


if __name__ == "__main__":
    train_and_save_model()