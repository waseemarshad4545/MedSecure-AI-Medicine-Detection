import joblib
import pandas as pd


def verify_medicine_sample(sample: dict, model_path: str = "medsecure_model.joblib") -> dict:
    model = joblib.load(model_path)
    input_df = pd.DataFrame([sample])

    prediction = int(model.predict(input_df)[0])
    probabilities = model.predict_proba(input_df)[0]

    label = "COUNTERFEIT (HIGH RISK)" if prediction == 1 else "GENUINE (VERIFIED)"
    confidence = float(probabilities[prediction]) * 100

    return {
        "status": label,
        "confidence_percent": round(confidence, 2),
        "counterfeit_probability": round(float(probabilities[1]) * 100, 2),
    }


if __name__ == "__main__":
    # Example 1: Genuine pharmaceutical batch sample
    genuine_sample = {
        "hologram_reflectance_score": 0.91,
        "print_sharpness_dpi": 610,
        "color_delta_e": 1.4,
        "qr_cryptographic_valid": 1,
        "batch_checksum_valid": 1,
        "packaging_weight_mg": 421.5,
    }

    # Example 2: Suspicious counterfeit sample
    suspicious_sample = {
        "hologram_reflectance_score": 0.38,
        "print_sharpness_dpi": 310,
        "color_delta_e": 7.9,
        "qr_cryptographic_valid": 0,
        "batch_checksum_valid": 0,
        "packaging_weight_mg": 388.0,
    }

    print("--- Sample 1 Verification ---")
    print(verify_medicine_sample(genuine_sample))

    print("\n--- Sample 2 Verification ---")
    print(verify_medicine_sample(suspicious_sample))