import tensorflow as tf
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.applications import Xception
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

# 1. Paths
PROCESSED_DIR = r'C:\Users\sanab\Deepfake_Detection_Project\data\processed\images'
MODEL_SAVE_PATH = r'C:\Users\sanab\Deepfake_Detection_Project\models\image_model.h5'

# 2. Data Preparation
# Note: Target size must be 299x299 for Xception
datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    width_shift_range=0.2,
    height_shift_range=0.2,
    horizontal_flip=True,
    validation_split=0.2
)

train_gen = datagen.flow_from_directory(
    PROCESSED_DIR,
    target_size=(299, 299),
    batch_size=16,
    class_mode='binary',
    subset='training'
)

val_gen = datagen.flow_from_directory(
    PROCESSED_DIR,
    target_size=(299, 299),
    batch_size=16,
    class_mode='binary',
    subset='validation'
)

# 3. Build Model (Transfer Learning)
# Using pre-trained weights from ImageNet 
base_model = Xception(weights='imagenet', include_top=False, input_shape=(299, 299, 3))
base_model.trainable = False  # Freeze base layers first

model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dropout(0.5),
    layers.Dense(1, activation='sigmoid')
])

# 4. Compile and Initial Training
model.compile(
    optimizer=optimizers.Adam(learning_rate=0.001),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

print("Starting Initial Training (Head only)...")
model.fit(train_gen, validation_data=val_gen, epochs=5)

# 5. Fine-Tuning (Unfreeze the top layers)
print("Starting Fine-Tuning (Unfreezing base model)...")
base_model.trainable = True
# Freeze the first 100 layers and unfreeze the rest
for layer in base_model.layers[:100]:
    layer.trainable = False

# Re-compile with a much lower learning rate
model.compile(
    optimizer=optimizers.Adam(learning_rate=0.00001), 
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# Callbacks to save the best version and prevent overfitting
callbacks = [
    EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
    ModelCheckpoint(MODEL_SAVE_PATH, save_best_only=True)
]

model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=20,
    callbacks=callbacks
)

print(f"Final Xception Model Saved to: {MODEL_SAVE_PATH}")