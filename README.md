# ♻️ Smart Waste Classification System - CODE QUEST 2026

An AI-powered web application capable of classifying waste materials into predefined categories using Transfer Learning (MobileNetV2). Developed for the Faculty of Computing and Information Technology (FCIT), NIIBS Campus.

## 🚀 Live Demo
You can access the deployed application here: [Insert your Streamlit App URL here]

## 🛠️ Features
- **Image Upload:** Users can upload waste images (`.jpg`, `.jpeg`, `.png`).
- **Real-time Prediction:** Classifies waste into 8 predefined categories.
- **Confidence Score:** Displays how confident the model is with its prediction.
- **Class Probabilities:** Visualizes the probability distribution across all 8 classes.

## 📦 Supported Waste Categories
1. Battery
2. Biological
3. Cardboard
4. Glass
5. Metal
6. Paper
7. Plastic
8. Shoes

## 🧠 Model Architecture & Technical Stack
- **Framework:** Python, TensorFlow / Keras
- **Base Model:** MobileNetV2 (Pre-trained on ImageNet)
- **Techniques Used:** Transfer Learning (Frozen base layers), Data Augmentation (Random Flip & Rotation)
- **Interface:** Streamlit Web Framework
- **Deployment:** GitHub & Streamlit Community Cloud

## 📂 Repository Structure
- `app.py` - Main Streamlit web application code.
- `requirements.txt` - Required python dependencies.
- `class_names.json` - Saved list of target waste categories.
- `waste_classifier_model.keras` - The final trained Deep Learning model file.
- `README.md` - Project documentation.

---
*Organized By: Faculty of Computing and Information Technology (FCIT), NIIBS Campus.*
