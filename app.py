from flask import Flask, render_template, request, url_for
import os
import cv2
import librosa
import numpy as np
from tensorflow.keras.models import load_model

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads/'

# 1. Load trained models
image_model = load_model('models/image_model.h5')
audio_model = load_model('models/audio_model.h5')

def predict_image(path):
    img = cv2.imread(path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    # Xception requires 299x299
    img = cv2.resize(img, (299, 299)) / 255.0
    img = np.expand_dims(img, axis=0)
    pred = image_model.predict(img, verbose=0)[0][0]
    # Mapping: 0=Fake, 1=Real
    return ("FAKE", (1-pred)*100) if pred < 0.5 else ("REAL", pred*100)

def predict_audio(path):
    audio, _ = librosa.load(path, sr=16000)
    mfcc = librosa.feature.mfcc(y=audio, sr=16000, n_mfcc=40)
    # Pad or truncate to 128 frames
    if mfcc.shape[1] < 128:
        mfcc = np.pad(mfcc, ((0,0), (0, 128 - mfcc.shape[1])))
    else:
        mfcc = mfcc[:, :128]
    mfcc = np.expand_dims(mfcc.T, axis=0)
    pred = audio_model.predict(mfcc, verbose=0)[0][0]
    # Mapping: 0=Real, 1=Fake
    return ("FAKE", pred*100) if pred > 0.5 else ("REAL", (1-pred)*100)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/detector', methods=['GET', 'POST'])
def detector():
    if request.method == 'POST':
        file = request.files['file']
        m_type = request.form.get('media_type')
        if file:
            filename = file.filename
            path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(path)
            res, conf = predict_image(path) if m_type == 'video' else predict_audio(path)
            return render_template('detector.html', result=res, confidence=round(conf, 2), 
                                   file_name=filename, media_type=m_type)
    return render_template('detector.html')

@app.route('/about')
def about():
    return render_template('about.html')

if __name__ == '__main__':
    if not os.path.exists(app.config['UPLOAD_FOLDER']):
        os.makedirs(app.config['UPLOAD_FOLDER'])
    app.run(debug=True)