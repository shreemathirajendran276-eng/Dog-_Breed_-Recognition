import numpy as np
from tensorflow.keras.models import load_model

# Load class indices
class_indices = np.load("class_indices.npy", allow_pickle=True).item()
print("Classes:", class_indices)

# Load model
model = load_model("dog_breed_model_adam.h5")
print("Model loaded successfully!")