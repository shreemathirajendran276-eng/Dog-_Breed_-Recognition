import os
import shutil
import random

# ==============================
# PATH CONFIGURATION (FIXED)
# ==============================

# Actual source directory where breed folders exist
SOURCE_DIR = os.path.join("images", "Images")

# Output base directory
BASE_DIR = "dataset"

TRAIN_DIR = os.path.join(BASE_DIR, "train")
VAL_DIR = os.path.join(BASE_DIR, "validation")
TEST_DIR = os.path.join(BASE_DIR, "test")

# ==============================
# CREATE OUTPUT DIRECTORIES
# ==============================

os.makedirs(TRAIN_DIR, exist_ok=True)
os.makedirs(VAL_DIR, exist_ok=True)
os.makedirs(TEST_DIR, exist_ok=True)

# ==============================
# SPLIT RATIOS
# ==============================

TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# ==============================
# DATASET SPLITTING
# ==============================

for breed in os.listdir(SOURCE_DIR):
    breed_path = os.path.join(SOURCE_DIR, breed)

    # Skip if not a directory
    if not os.path.isdir(breed_path):
        continue

    # Read only image files
    images = [
        img for img in os.listdir(breed_path)
        if img.lower().endswith(('.jpg', '.jpeg', '.png'))
    ]

    if len(images) == 0:
        continue

    random.shuffle(images)

    total_images = len(images)
    train_end = int(TRAIN_RATIO * total_images)
    val_end = train_end + int(VAL_RATIO * total_images)

    train_images = images[:train_end]
    val_images = images[train_end:val_end]
    test_images = images[val_end:]

    # Create breed folders
    for split_dir in [TRAIN_DIR, VAL_DIR, TEST_DIR]:
        os.makedirs(os.path.join(split_dir, breed), exist_ok=True)

    # Copy train images
    for img in train_images:
        shutil.copy(
            os.path.join(breed_path, img),
            os.path.join(TRAIN_DIR, breed, img)
        )

    # Copy validation images
    for img in val_images:
        shutil.copy(
            os.path.join(breed_path, img),
            os.path.join(VAL_DIR, breed, img)
        )

    # Copy test images
    for img in test_images:
        shutil.copy(
            os.path.join(breed_path, img),
            os.path.join(TEST_DIR, breed, img)
        )

    print(f"✔ {breed} → Train:{len(train_images)}  Val:{len(val_images)}  Test:{len(test_images)}")

print("\n✅ Dataset split completed successfully!")
