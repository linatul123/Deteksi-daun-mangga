import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import json

# Lokasi dataset
train_dir = "dataset/train"
val_dir = "dataset/validation"

# Pre-processing dan augmentasi data
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True
)

val_datagen = ImageDataGenerator(
    rescale=1./255
)

# Load dataset
train_data = train_datagen.flow_from_directory(
    train_dir,
    target_size=(128, 128),
    batch_size=16,
    class_mode="categorical"
)

val_data = val_datagen.flow_from_directory(
    val_dir,
    target_size=(128, 128),
    batch_size=16,
    class_mode="categorical"
)

# Jumlah kelas otomatis dari jumlah folder
num_classes = train_data.num_classes
print("Jumlah kelas:", num_classes)
print("Daftar kelas:", train_data.class_indices)

# Simpan label kelas
with open("class_indices.json", "w") as f:
    json.dump(train_data.class_indices, f)

# Model CNN
model = models.Sequential([
    layers.Input(shape=(128, 128, 3)),

    layers.Conv2D(32, (3, 3), activation="relu"),
    layers.MaxPooling2D(2, 2),

    layers.Conv2D(64, (3, 3), activation="relu"),
    layers.MaxPooling2D(2, 2),

    layers.Conv2D(128, (3, 3), activation="relu"),
    layers.MaxPooling2D(2, 2),

    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.5),

    # Output otomatis sesuai jumlah kelas
    layers.Dense(num_classes, activation="softmax")
])

# Compile model
model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# Training model
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=5
)

# Simpan model
model.save("model_daun_mangga.h5")

print("Training selesai.")
print("Model tersimpan: model_daun_mangga.h5")
print("Label kelas tersimpan: class_indices.json")