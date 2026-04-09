
import cv2
import numpy as np
import random

def predict_disease(image):
    img = np.array(image)
    img = cv2.resize(img, (128,128))

    diseases = ["Healthy", "Leaf Spot", "Blight", "Rust"]
    result = random.choice(diseases)
    confidence = round(random.uniform(80, 99), 2)

    return result, confidence

