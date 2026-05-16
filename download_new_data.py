import kagglehub
import os
import shutil

# 1. Download the latest version of the high-quality dataset
print("Downloading high-quality deepfake image dataset...")
path = kagglehub.dataset_download("saurabhbagchi/deepfake-image-detection")

print("Path to dataset files:", path)

# 2. Define your project's raw data target
TARGET_DIR = r'C:\Users\sanab\Deepfake_Detection_Project\data\raw\new_images'

# 3. Move the files to your project folder
if not os.path.exists(TARGET_DIR):
    os.makedirs(TARGET_DIR)

# Move extracted files to your target directory
for item in os.listdir(path):
    s = os.path.join(path, item)
    d = os.path.join(TARGET_DIR, item)
    if os.path.isdir(s):
        shutil.copytree(s, d, dirs_exist_ok=True)
    else:
        shutil.copy2(s, d)

print(f"Dataset successfully moved to: {TARGET_DIR}")