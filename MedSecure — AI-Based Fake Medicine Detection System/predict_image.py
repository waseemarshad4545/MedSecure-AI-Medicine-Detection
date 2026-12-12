import os
import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageFilter


def extract_image_features(image_path: str) -> dict:
    """
    Extracts visual & print-quality features from a medicine/tablet image
    and maps them onto the MedSecure model feature space.
    """
    img = Image.open(image_path).convert("RGB")

    # Convert to grayscale for edge/sharpness analysis
    gray = img.convert("L")
    edges = gray.filter(ImageFilter.FIND_EDGES)
    edge_arr = np.asarray(edges, dtype=np.float32)
    rgb_arr = np.asarray(img, dtype=np.float32)

    # Edge strength approximates print/border sharpness
    edge_mean = float(np.mean(edge_arr))
    sharpness_dpi = float(np.clip(220.0 + edge_mean * 6.5, 180.0, 680.0))

    # Color channel spread approximates color consistency / deviation
    r_mean, g_mean, b_mean = np.mean(rgb_arr[:, :, 0]), np.mean(rgb_arr[:, :, 1]), np.mean(rgb_arr[:, :, 2])
    color_spread = float(np.std([r_mean, g_mean, b_mean]))
    color_delta_e = float(np.clip(12.0 - (color_spread / 8.0), 0.5, 12.0))

    # Reflectance / brightness score (0.0 to 1.0)
    brightness = float(np.mean(rgb_arr)) / 255.0
    hologram_reflectance_score = float(np.clip(0.35 + brightness * 0.6, 0.1, 0.98))

    # If image is reasonably sharp & clear, default QR/batch flags to 1 unless very blurry
    is_clear = 1 if sharpness_dpi >= 420 else 0

    return {
        "hologram_reflectance_score": round(hologram_reflectance_score, 3),
        "print_sharpness_dpi": round(sharpness_dpi, 1),
        "color_delta_e": round(color_delta_e, 2),
        "qr_cryptographic_valid": is_clear,
        "batch_checksum_valid": is_clear,
        "packaging_weight_mg": 415.0,
    }


def predict_from_image(image_path: str, model_path: str = "medsecure_model.joblib") -> dict:
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    model = joblib.load(model_path)
    features = extract_image_features(image_path)
    df = pd.DataFrame([features])

    pred = int(model.predict(df)[0])
    probs = model.predict_proba(df)[0]

    status = "COUNTERFEIT / SUSPICIOUS" if pred == 1 else "GENUINE / CLEAR"
    confidence = round(float(probs[pred]) * 100, 2)

    return {
        "image": os.path.basename(image_path),
        "status": status,
        "confidence_percent": confidence,
        "extracted_features": features,
    }


if __name__ == "__main__":
    # Apni tablet ya medicine strip ki image ka path yahan dein
    test_image = "pills.webp"

    result = predict_from_image(test_image)
    print("\n--- Image Verification Result ---")
    for k, v in result.items():
        print(f"{k}: {v}")