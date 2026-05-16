import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt

# 1. Paths
PROCESSED_DIR = r'C:\Users\sanab\Deepfake_Detection_Project\data\processed\images'

# 2. Data Augmentation (Crucial for small datasets)
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    horizontal_flip=True,
    validation_split=0.2  # Uses 20% of your data for testing
)

train_gen = train_datagen.flow_from_directory(
    PROCESSED_DIR, target_size=(224, 224), batch_size=16, 
    class_mode='binary', subset='training')

val_gen = train_datagen.flow_from_directory(
    PROCESSED_DIR, target_size=(224, 224), batch_size=16, 
    class_mode='binary', subset='validation')

# 3. Model Architecture
model = models.Sequential([
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(224, 224, 3)),
    layers.MaxPooling2D(2, 2),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D(2, 2),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5), # Prevents overfitting
    layers.Dense(1, activation='sigmoid')
])

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# 4. Training
history = model.fit(train_gen, validation_data=val_gen, epochs=20)

# 5. Save Model
model.save(r'C:\Users\sanab\Deepfake_Detection_Project\models\image_model.h5')
print("Image Model Trained and Saved!")