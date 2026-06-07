import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import json

# වෙබ් පිටුවේ තේමාව සකස් කිරීම
st.set_page_config(page_title="Smart Waste Classifier", page_icon="♻️", layout="centered")

st.title("♻️ Smart Waste Classification System")
st.write("FCIT - CODE QUEST 2026 | AI-Based Application Development Challenge")
st.write("Upload an image of a waste item to predict its category with confidence score.")

# Model එක සහ Class Names මතකයට (Cache) ලබාගැනීම
@st.cache_resource
def load_resources():
    with open('class_names.json', 'r') as f:
        classes = json.load(f)
    model = tf.keras.models.load_model('waste_classifier_model.keras')
    return classes, model

try:
    class_names, model = load_resources()
except Exception as e:
    st.error(f"Error loading model/classes: {e}")

# පින්තූර Upload කරන ස්ථානය හැදීම
uploaded_file = st.file_uploader("Choose a waste image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # පින්තූරය වෙබ් අඩවියේ පෙන්වීම
    image = Image.open(uploaded_file).convert('RGB')
    st.image(image, caption='Uploaded Image', use_container_width=True)
    
    st.write("⏳ Classifying...")
    
    # Preprocessing (පින්තූරය Model එකට ගැලපෙන සයිස් එකට හැදීම)
    img = image.resize((224, 224))
    img_array = np.array(img)
    img_array = np.expand_dims(img_array, axis=0) # Batch dimension එකක් එකතු කිරීම
    
    # Prediction (හඳුනාගැනීම සිදුකිරීම)
    predictions = model.predict(img_array)
    best_class_idx = np.argmax(predictions[0])
    predicted_label = class_names[best_class_idx]
    confidence = predictions[0][best_class_idx] * 100
    
    # ප්‍රතිඵල වෙබ් පිටුවේ ලස්සනට පෙන්වීම
    st.success(f"**Predicted Category:** {predicted_label.upper()}")
    st.metric(label="Confidence Score", value=f"{confidence:.2f}%")
    
    # සියලුම ජාති වල සම්භාවිතාවය (Probabilities) බාර් එකකින් පෙන්වීම (PDF එකේ ඉල්ලලා තිබුණා)
    st.write("### Detailed Class Probabilities:")
    for idx, name in enumerate(class_names):
        prob = predictions[0][idx] * 100
        st.write(f"- **{name.capitalize()}**: {prob:.2f}%")
        st.progress(int(prob))
