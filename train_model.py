# 📦 Import libraries
import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense

# 🔕 Hide warnings (optional)
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
print("🚀 Code started")
# 📁 Dataset path
path = "D:/intern project 1/crop_disease_app/PlantVillage"
print("Path exists:", os.path.exists(path))
print("Folders:", os.listdir(path))

data = []
labels = []

# 📂 Get class names
class_names = [folder for folder in os.listdir(path) if os.path.isdir(os.path.join(path, folder))]

print("Classes:", class_names)

# 📸 Load images
for label, folder in enumerate(class_names):
    folder_path = os.path.join(path, folder)

    for img in os.listdir(folder_path):
        img_path = os.path.join(folder_path, img)

        image = cv2.imread(img_path)

        if image is None:
            continue

        image = cv2.resize(image, (64, 64))

        data.append(image)
        labels.append(label)

# 🔍 Check data
print("Total images loaded:", len(data))

# ❌ If no images → stop
if len(data) == 0:
    print("❌ No images found! Check dataset path.")
    exit()
# 🔄 Convert to numpy
data = np.array(data, dtype=np.float32) / 255.0
labels = np.array(labels)

# 🎯 One-hot encoding
num_classes = len(class_names)
labels = to_categorical(labels, num_classes)

# 🔀 Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    data, labels, test_size=0.2, random_state=42
)

# 🧠 CNN Model
from tensorflow.keras import Input

model = Sequential()

# ✅ Correct input layer
model.add(Input(shape=(64, 64, 3)))

model.add(Conv2D(32, (3,3), activation='relu'))
model.add(MaxPooling2D(2,2))

model.add(Conv2D(64, (3,3), activation='relu'))
model.add(MaxPooling2D(2,2))

model.add(Flatten())

model.add(Dense(128, activation='relu'))
model.add(Dense(len(labels[0]), activation='softmax'))
# ⚙️ Compile
model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# 🚀 Train
print("🚀 Training started...")
model.fit(X_train, y_train,
          epochs=5,
          validation_data=(X_test, y_test))


from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

y_pred = model.predict(X_test)
y_pred_classes = np.argmax(y_pred, axis=1)
y_true = np.argmax(y_test, axis=1)

cm = confusion_matrix(y_true, y_pred_classes)

sns.heatmap(cm, annot=True)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# 💾 Save model
model.save("plant_disease_model.h5")

print("✅ Model Training Completed & Saved!")