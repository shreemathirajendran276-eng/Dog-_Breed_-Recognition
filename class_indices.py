
import numpy as np
import os
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# Dataset paths
BASE_DIR = "dataset"
TRAIN_DIR = os.path.join(BASE_DIR, "train")

# Image parameters
IMG_SIZE = (224, 224)
BATCH_SIZE = 32

# Create data generator
train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input
)

# Load train dataset
train_generator = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical"
)

# Get class indices
class_indices = train_generator.class_indices
print("Class indices:", class_indices)

# Save class indices to a .npy file
np.save("class_indices.npy", class_indices)
print("class_indices.npy file has been saved in the current folder.")