import os
import librosa
import numpy as np
import pickle

RAW_AUDIO_PATH = r'C:\Users\sanab\Deepfake_Detection_Project\data\raw\audio'
PROCESSED_PATH = r'C:\Users\sanab\Deepfake_Detection_Project\data\processed\audio'

def extract_mfcc(file_path):
    try:
        # Load audio (16kHz is standard for deepfake detection)
        audio, sr = librosa.load(file_path, sr=16000)
        # Extract 40 MFCC features
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
        # Standardize length to 128 frames (padding/truncating)
        if mfcc.shape[1] < 128:
            mfcc = np.pad(mfcc, ((0,0), (0, 128 - mfcc.shape[1])), mode='constant')
        else:
            mfcc = mfcc[:, :128]
        return mfcc
    except Exception as e:
        return None

features, labels = [], []
# Loop through real and fake folders
for folder in os.listdir(RAW_AUDIO_PATH):
    label = 0 if folder == 'real_samples' else 1
    folder_full_path = os.path.join(RAW_AUDIO_PATH, folder)
    
    if os.path.isdir(folder_full_path):
        print(f"Processing {folder}...")
        for file in os.listdir(folder_full_path)[:500]: # Sample 500 per folder to save time
            if file.endswith('.wav'):
                data = extract_mfcc(os.path.join(folder_full_path, file))
                if data is not None:
                    features.append(data)
                    labels.append(label)

# Save the processed arrays
np.save(os.path.join(PROCESSED_PATH, 'X_audio.npy'), np.array(features))
np.save(os.path.join(PROCESSED_PATH, 'y_audio.npy'), np.array(labels))
print("Audio preprocessing complete!")