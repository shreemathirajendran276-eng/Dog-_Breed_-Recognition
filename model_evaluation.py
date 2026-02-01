# model_evaluation.py
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os
from sklearn.metrics import confusion_matrix, classification_report

# =========================
# Parameters
# =========================
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
BASE_DIR = "dataset"
TEST_DIR = os.path.join(BASE_DIR, "test")
CLASS_NAMES = sorted(os.listdir(os.path.join(BASE_DIR, "train")))

# =========================
# Load Test Dataset
# =========================
test_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)
test_generator = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="categorical",
    shuffle=False
)

# =========================
# Load Models
# =========================
models = {
    "Adam": tf.keras.models.load_model("dog_breed_model_adam.h5"),
    "RMSProp": tf.keras.models.load_model("model_rmsprop.h5"),
    "SGD": tf.keras.models.load_model("model_sgd.h5")
}

# =========================
# Evaluate Each Model
# =========================
results = {}
for opt_name, model in models.items():
    print(f"\nEvaluating {opt_name} Optimizer Model...")
    loss, acc = model.evaluate(test_generator, verbose=1)
    print(f"{opt_name} Test Accuracy: {acc*100:.2f}%")
    results[opt_name] = acc

# =========================
# Select Best Model
# =========================
best_optimizer = max(results, key=results.get)
print(f"\nBest Optimizer Based on Test Accuracy: {best_optimizer}")
best_model = models[best_optimizer]

# =========================
# Predictions and Confusion Matrix
# =========================
Y_pred = best_model.predict(test_generator, verbose=1)
y_pred = np.argmax(Y_pred, axis=1)
y_true = test_generator.classes

# Confusion Matrix
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(12,10))
sns.heatmap(cm, annot=False, fmt="d", cmap="Blues")
plt.title(f"Confusion Matrix - Best Model ({best_optimizer})")
plt.xlabel("Predicted Labels")
plt.ylabel("True Labels")
plt.show()

# =========================
# Classification Report
# =========================
print(f"\nClassification Report for Best Model ({best_optimizer}):\n")
report = classification_report(y_true, y_pred, target_names=CLASS_NAMES)
print(report)

# =========================
# Accuracy & Loss Curves
# =========================
# If you have saved the training history as history_adam, etc., you can plot
# Here, we assume models were trained and history saved separately
# (Optional: You can load history files and plot)
# Example plotting function for one model:
"""
plt.figure(figsize=(10,5))
plt.plot(history_adam.history['accuracy'], label='train_accuracy')
plt.plot(history_adam.history['val_accuracy'], label='val_accuracy')
plt.title(f'{best_optimizer} Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.show()
"""
print("\nModule 5 Completed: Models evaluated, confusion matrix plotted, best optimizer selected, classification report generated.")