import os
import librosa
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

# Paths
AUDIO_PATH = r'C:\Users\sanab\Deepfake_Detection_Project\data\raw\audio'
PROCESSED_PATH = r'C:\Users\sanab\Deepfake_Detection_Project\data\processed\audio'

def extract_features():
    X, y = [], []
    for folder in os.listdir(AUDIO_PATH):
        # Map 'real_samples' to 0, all others (OpenAI, VALLE, etc.) to 1
        label = 0 if folder == 'real_samples' else 1
        folder_full_path = os.path.join(AUDIO_PATH, folder)
        
        if os.path.isdir(folder_full_path):
            print(f"Processing {folder}...")
            for file in os.listdir(folder_full_path)[:400]: # Sample 400 per folder
                if file.endswith('.wav'):
                    try:
                        audio, _ = librosa.load(os.path.join(folder_full_path, file), sr=16000)
                        mfcc = librosa.feature.mfcc(y=audio, sr=16000, n_mfcc=40)
                        if mfcc.shape[1] < 128:
                            mfcc = np.pad(mfcc, ((0,0), (0, 128 - mfcc.shape[1])))
                        else:
                            mfcc = mfcc[:, :128]
                        X.append(mfcc.T) # Transpose for LSTM (Time_Steps, Features)
                        y.append(label)
                    except:
                        continue
    return np.array(X), np.array(y)

# Load or Extract
print("Extracting audio features (this may take a few minutes)...")
X, y = extract_features()

# LSTM Architecture
model = models.Sequential([
    layers.Input(shape=(128, 40)),
    layers.LSTM(64, return_sequences=True),
    layers.LSTM(64),
    layers.Dense(32, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

print("Starting LSTM training...")
model.fit(X, y, epochs=15, batch_size=32, validation_split=0.2)

model.save(r'C:\Users\sanab\Deepfake_Detection_Project\models\audio_model.h5')
print("Audio LSTM Model Saved!")