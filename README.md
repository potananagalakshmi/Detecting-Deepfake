# Deepfake Detection Project

## Overview
This project is an AI-based system that detects whether a given image, video, or audio is real or fake using deep learning techniques.

## Features
- Detects real vs fake media
- Uses CNN models for prediction
- Supports image and audio input
- Simple web interface using Flask

## Tech Stack
- Python
- TensorFlow / Keras
- OpenCV
- Flask
- NumPy, Librosa

## Project Structure
- models/ - trained models  
- static/ - CSS and JS files  
- templates/ - HTML files  
- app.py - main application  

## Setup
1. Clone the repo  
2. Create virtual environment: `python -m venv venv`  
3. Activate: `.\venv\Scripts\Activate.ps1`  
4. Install dependencies: `pip install -r requirements.txt`  
5. Run: `python app.py`  

## Output
- Displays result as REAL or FAKE with confidence score

## Future Improvements
- Improve accuracy  
- Add real-time detection  
- Deploy online  

## Author
Naga Lakshmi
