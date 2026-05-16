import cv2
import os

# 1. Define Paths (List of all source directories)
INPUT_BASE = [
    r'C:\Users\sanab\Deepfake_Detection_Project\data\raw\video\train-20250112T065955Z-001\train',
    r'C:\Users\sanab\Deepfake_Detection_Project\data\raw\video\test-20250112T065939Z-001\test'
]
OUTPUT_BASE = r'C:\Users\sanab\Deepfake_Detection_Project\data\processed\images'

# 2. Load Face Detector
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

def process_and_save(category):
    output_path = os.path.join(OUTPUT_BASE, category)
    
    # Create output directory if it doesn't exist
    if not os.path.exists(output_path):
        os.makedirs(output_path)
    
    print(f"Starting preprocessing for: {category}")
    total_count = 0
    
    # LOOP through each directory in your list
    for i, base_path in enumerate(INPUT_BASE):
        input_path = os.path.join(base_path, category)
        
        if not os.path.exists(input_path):
            print(f"Skipping missing directory: {input_path}")
            continue

        print(f"  -> Reading from: ...{input_path[-30:]}")
        
        for filename in os.listdir(input_path):
            if filename.lower().endswith(('.jpg', '.png', '.jpeg')):
                img_path = os.path.join(input_path, filename)
                img = cv2.imread(img_path)
                
                if img is None:
                    continue
                    
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                faces = face_cascade.detectMultiScale(gray, 1.1, 4)
                
                for (x, y, w, h) in faces:
                    face = img[y:y+h, x:x+w]
                    face_resized = cv2.resize(face, (299, 299))
                    
                    # Add a prefix (dir0_, dir1_) to filename to avoid overwriting
                    unique_name = f"dir{i}_{filename}"
                    cv2.imwrite(os.path.join(output_path, unique_name), face_resized)
                    total_count += 1
                    break 
                
    print(f"Finished! Total processed {total_count} faces for {category}.\n")

# Run for both real and fake folders
process_and_save('real')
process_and_save('fake')