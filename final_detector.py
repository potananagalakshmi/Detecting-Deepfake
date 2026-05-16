import os
import cv2
import librosa
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model

# 1. Load trained models
print("Loading Deep Learning Models...")
# Paths to your saved .h5 files
IMG_MODEL_PATH = r'C:\Users\sanab\Deepfake_Detection_Project\models\image_model.h5'
AUD_MODEL_PATH = r'C:\Users\sanab\Deepfake_Detection_Project\models\audio_model.h5'

image_model = load_model(IMG_MODEL_PATH)
audio_model = load_model(AUD_MODEL_PATH)

def predict_image(file_path):
    # Load and Preprocess Image
    img = cv2.imread(file_path)
    if img is None:
        return None, "Error: Could not read image."

    # Face Detection
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)
    
    if len(faces) > 0:
        x, y, w, h = faces[0]
        img = img[y:y+h, x:x+w]
    
    # --- CHANGE THIS LINE ---
    # Change (224, 224) to (299, 299) to match Xception requirements
    img = cv2.resize(img, (299, 299)) / 255.0
    # ------------------------
    
    img = np.expand_dims(img, axis=0)
    
    # Prediction
    prediction = image_model.predict(img, verbose=0)[0][0]
    
    # MAPPING: {'fake': 0, 'real': 1}
    if prediction < 0.5:
        result = "FAKE"
        confidence = (1 - prediction) * 100
    else:
        result = "REAL"
        confidence = prediction * 100
        
    return result, confidence

def predict_audio(file_path):
    # Load and extract MFCC features
    audio, _ = librosa.load(file_path, sr=16000)
    mfcc = librosa.feature.mfcc(y=audio, sr=16000, n_mfcc=40)
    
    # Pad/Truncate to 128 time frames (matches training)
    if mfcc.shape[1] < 128:
        mfcc = np.pad(mfcc, ((0,0), (0, 128 - mfcc.shape[1])))
    else:
        mfcc = mfcc[:, :128]
    
    mfcc = mfcc.T 
    mfcc = np.expand_dims(mfcc, axis=0)
    
    # Prediction
    prediction = audio_model.predict(mfcc, verbose=0)[0][0]
    
    # MAPPING: {real_samples: 0, fake_folders: 1}
    # If prediction is closer to 1, it is FAKE.
    if prediction > 0.5:
        result = "FAKE"
        confidence = prediction * 100
    else:
        result = "REAL"
        confidence = (1 - prediction) * 100
        
    return result, confidence

def run_system(file_path):
    if not os.path.exists(file_path):
        print(f"Error: The path '{file_path}' does not exist.")
        return

    ext = os.path.splitext(file_path)[1].lower()
    
    print(f"\nAnalyzing file: {os.path.basename(file_path)}...")
    
    if ext in ['.jpg', '.png', '.jpeg']:
        res, conf = predict_image(file_path)
        media = "Image"
    elif ext in ['.wav', '.mp3']:
        res, conf = predict_audio(file_path)
        media = "Audio"
    else:
        print("Unsupported file format. Please upload JPG/PNG or WAV/MP3.")
        return

    print(f"--------------------------------")
    print(f"Media Type:     {media}")
    print(f"Classification: {res}")
    print(f"Confidence:     {conf:.2f}%")
    print(f"--------------------------------")

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        run_system(sys.argv[1])
    else:
        # Ask for input if no argument is provided
        path = input("Enter the full path to the image or audio file: ").strip('"')
        run_system(path)