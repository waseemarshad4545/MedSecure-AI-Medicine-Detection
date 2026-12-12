# MedSecure — AI-Based Fake Medicine Detection System

MedSecure is a machine learning-based pharmaceutical verification system designed to detect counterfeit medicines using packaging optical metrics, cryptographic batch validation, and physical tolerances.

## Problem Statement
Counterfeit pharmaceuticals pose severe public health risks globally. MedSecure combines multi-modal packaging indicators—such as hologram reflectance, print DPI sharpness, color deviation ($\Delta E$), QR cryptographic signature validity, and batch checksum verification—to classify medicine packages as **Genuine** or **Counterfeit** with high precision.

## Architecture & Pipeline
1. **Feature Extraction & Ingestion:** Captures optical, print-quality, and supply-chain cryptographic features.
2. **Preprocessing:** Standardizes continuous numerical features using `StandardScaler`.
3. **Classification Model:** Ensemble `RandomForestClassifier` trained on balanced genuine/counterfeit feature distributions.
4. **Inference Engine:** Outputs binary verification status along with calibrated risk probabilities.

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt