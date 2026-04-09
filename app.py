
import streamlit as st
import numpy as np
import cv2
from tensorflow.keras.models import load_model

# Load model
model = load_model("plant_disease_model.h5")


# 📂 Class names (👉 INGA dhaan add pannanum)
classes = [
    "Pepper_bell_healthy",
    "Potato_Early_blight",
    "Potato_healthy",
    "Potato_Late_blight",
    "Tomato_Target_Spot",
    "Tomato_Tomato_mosaic_virus",
    "Tomato_Tomato_YellowLeaf_Curl_Virus",
    "Tomato_Bacterial_spot",
    "Tomato_Early_blight",
    "Tomato_healthy",
    "Tomato_Late_blight",
    "Tomato_Leaf_Mold",
    "Tomato_Septoria_leaf_spot",
    "Tomato_Spider_mites_Two_spotted_spider_mite"
]

# Remedies
remedies = {
    "Potato_Early_blight": "Use fungicides and remove infected leaves",
    "Potato_Late_blight": "Avoid overhead watering, use resistant varieties",
    "Tomato_Early_blight": "Use crop rotation and fungicides",
    "Tomato_Late_blight": "Remove infected plants immediately",
    "Tomato_Bacterial_spot": "Use copper-based sprays",
    "Tomato_Leaf_Mold": "Improve air circulation",
    "Tomato_Septoria_leaf_spot": "Remove infected leaves",
    "Tomato_Target_Spot": "Use appropriate fungicide",
    "Tomato_Tomato_mosaic_virus": "Remove infected plants",
    "Tomato_Tomato_YellowLeaf_Curl_Virus": "Control whiteflies",
    "Tomato_Spider_mites_Two_spotted_spider_mite": "Use miticides",
    "Potato_healthy": "Plant is healthy 🌿",
    "Tomato_healthy": "Plant is healthy 🌿",
    "Pepper_bell_healthy": "Plant is healthy 🌿"
}


st.title("🌿 Crop Disease Detection")

uploaded_file = st.file_uploader("Upload leaf image", type=["jpg","png","jpeg"])

if uploaded_file is not None:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, 1)

    img = cv2.resize(img, (64, 64))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    prediction = model.predict(img)
    result = classes[np.argmax(prediction)]
    



    st.markdown(f"### 🌿 Disease: {result}")

    remedy = remedies.get(result)

    if remedy:
       st.markdown(f"### 💊 Remedy: {remedy}")
    else:
        st.error("Remedy not found ❌")

    st.image(uploaded_file, caption="Uploaded Image")
    st.success(f"Prediction: {result}")



