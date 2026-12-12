# 🛡️ MedSecure — AI-Based Fake Medicine Detection System

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/ML-scikit--learn-orange.svg)](https://scikit-learn.org/)
[![OpenCV](https://img.shields.io/badge/Computer%20Vision-OpenCV-green.svg)](https://opencv.org/)
[![Flask](https://img.shields.io/badge/Backend-Flask-lightgrey.svg)](https://flask.palletsprojects.com/)

**MedSecure** is an AI-driven medicine packaging authentication prototype designed to help detect counterfeit pharmaceutical products using computer vision feature extraction and machine learning classification.

---

## 📌 Problem Statement

Counterfeit and substandard medicines pose a severe threat to public health, patient safety, and supply-chain integrity worldwide. Fake pharmaceutical packaging often imitates genuine branding while exhibiting subtle physical anomalies in print sharpness, color consistency, texture, and surface reflectance that are difficult to verify reliably through manual inspection alone.

---

## 💡 Solution & Approach

MedSecure provides a lightweight, reproducible verification pipeline that analyzes images of medicine packaging and classifies them as **Authentic** or **Suspicious / Counterfeit**.

### Pipeline Overview
1. **Image Preprocessing (`OpenCV` & `Pillow`):**
   - Resizes and normalizes uploaded packaging images to ensure consistent input dimensions and lighting calibration.
2. **Visual & Packaging Feature Extraction:**
   - **Edge Sharpness:** Measures print clarity and micro-text definition using gradient/Laplacian variance metrics.
   - **Color Variation:** Analyzes RGB/HSV color distribution consistency to detect ink and printing discrepancies.
   - **Surface Reflectance & Texture:** Evaluates intensity histograms and local contrast patterns to flag anomalies in packaging material.
3. **Machine Learning Classification (`scikit-learn`):**
   - Trains a supervised classification model on extracted feature vectors to distinguish between genuine and counterfeit packaging samples.
4. **REST Inference API & Web Interface (`Flask`):**
   - Exposes modular endpoints for model inference, allowing users or client applications to upload a packaging image and receive real-time verification results.

---

## 🛠️ Tech Stack

* **Programming Language:** Python 3.9+
* **Machine Learning:** `scikit-learn`, `NumPy`, `pandas`
* **Image Processing & Computer Vision:** `OpenCV` (`opencv-python`), `Pillow` (`PIL`)
* **Backend & REST API:** `Flask`
* **Version Control:** Git & GitHub

---

## 📂 Project Structure

```text
MedSecure-AI-Medicine-Detection/
├── app.py                  # Flask application & REST inference endpoints
├── train.py                # Feature extraction & scikit-learn model training script
├── predict.py              # Standalone prediction / inference utility
├── utils/
│   └── features.py         # Edge sharpness, color variation & reflectance extraction
├── models/
│   └── classifier.pkl      # Saved trained ML model (generated after training)
├── dataset/
│   ├── authentic/          # Sample images of genuine medicine packaging
│   └── counterfeit/        # Sample images of counterfeit medicine packaging
├── static/                 # Uploaded test images / UI assets
├── templates/              # HTML interface templates (if applicable)
├── requirements.txt        # Python dependencies
└── README.md               # Project documentation
```

---

## 🚀 How to Run Locally

### 1. Clone the Repository
```bash
git clone https://github.com/waseemarshad4545/MedSecure-AI-Medicine-Detection.git
cd MedSecure-AI-Medicine-Detection
```

### 2. Create & Activate a Virtual Environment (Recommended)
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux / macOS
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```
*(If `requirements.txt` is not yet created, install core packages directly:)*
```bash
pip install flask scikit-learn opencv-python pillow numpy pandas
```

### 4. Train the Model
Ensure sample images are placed inside `dataset/authentic/` and `dataset/counterfeit/`, then run:
```bash
python train.py
```

### 5. Start the Flask Server
```bash
python app.py
```
The server will start locally at `http://127.0.0.1:5000/`.

---

## 📊 Sample Output

### Example API Response (`POST /predict`)
```json
{
  "status": "success",
  "prediction": "Authentic",
  "confidence": 0.92,
  "features": {
    "edge_sharpness": 148.65,
    "color_variance": 34.12,
    "reflectance_score": 0.78
  }
}
```

### Screenshots
> *Tip: Create a `docs/` or `screenshots/` folder in your repository, add screenshots of your web interface / terminal output, and link them below:*
```markdown
![Web Interface Screenshot](screenshots/ui_demo.png)
![Prediction Output](screenshots/prediction_result.png)
```

---

## 🔮 Future Improvements

* Expand the dataset with diverse pharmaceutical packaging types under varied lighting conditions.
* Integrate OCR (Optical Character Recognition) to cross-verify batch numbers, expiry dates, and manufacturer details.
* Add QR/barcode verification and containerize the Flask service with Docker for cloud deployment.

---

## 👨‍💻 Author

**Waseem Arshad**  
Software Engineering Undergraduate — Superior University, Lahore  
* GitHub: [@waseemarshad4545](https://github.com/waseemarshad4545)  
* Email: waseemarshad858@gmail.com<img width="1365" height="659" alt="image" src="https://github.com/user-attachments/assets/c33cb562-e82c-49ee-a01c-6f574e498e11" />
