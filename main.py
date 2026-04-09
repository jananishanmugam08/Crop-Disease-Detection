import os
import cv2
import numpy as np

data = []
labels = []

path = "D:/intern project 1/crop_disease_app/PlantVillage"


categories = os.listdir(path)

for category in categories:
    folder = os.path.join(path, category)
    label = categories.index(category)
    
    for img in os.listdir(path):
        img_path = os.path.join(folder, img)
        image = cv2.imread(img_path)
        
        if image is not None:
            image = cv2.resize(image, (224,224))
            data.append(image)
            labels.append(label)

data = np.array(data) / 255.0
labels = np.array(labels)

print("✅ Data Ready")
print("Shape:", data.shape)
print("Classes:", len(categories))