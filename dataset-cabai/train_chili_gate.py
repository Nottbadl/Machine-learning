"""Train a balanced cabai-vs-non-cabai gate ahead of disease diagnosis."""
import math
import os
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.models import load_model

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
SPLITS = {key: ROOT / "dataset_cabai_unified" / key for key in ("train", "val", "test")}
GATE_PATH = "model/model_cabai_gate.keras"


def image_paths(split, non_chili=False):
    if non_chili:
        folders = [SPLITS[split] / "Bukan Cabai"]
    else:
        folders = [p for p in SPLITS[split].iterdir() if p.is_dir() and p.name != "Bukan Cabai"]
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    return sorted(str(p) for folder in folders for p in folder.iterdir()
                  if p.is_file() and p.suffix.lower() in extensions)


def file_dataset(paths, label):
    labels = np.full((len(paths), 1), label, dtype=np.float32)
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))

    def decode(path, target):
        raw = tf.io.read_file(path)
        image = tf.image.decode_image(raw, channels=3, expand_animations=False)
        image.set_shape([None, None, 3])
        image = tf.image.resize(image, IMAGE_SIZE)
        return image, target

    return ds.map(decode, num_parallel_calls=tf.data.AUTOTUNE)


def balanced_stream(cabai_paths, non_cabai_paths, training=False):
    cabai = file_dataset(cabai_paths, 1.0).shuffle(min(1024, len(cabai_paths))).repeat()
    non_cabai = file_dataset(non_cabai_paths, 0.0).shuffle(min(128, len(non_cabai_paths))).repeat()
    ds = tf.data.Dataset.sample_from_datasets([cabai, non_cabai], [0.5, 0.5], seed=2026)
    if training:
        aug = tf.keras.Sequential([
            layers.RandomFlip("horizontal_and_vertical"),
            layers.RandomRotation(0.12),
            layers.RandomZoom(0.12),
            layers.RandomTranslation(0.06, 0.06),
        ])
        ds = ds.map(lambda x, y: (preprocess_input(aug(x, training=True)), y),
                    num_parallel_calls=tf.data.AUTOTUNE)
    else:
        ds = ds.map(lambda x, y: (preprocess_input(x), y),
                    num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


train_cabai, train_non = image_paths("train"), image_paths("train", True)
val_cabai, val_non = image_paths("val"), image_paths("val", True)
test_cabai, test_non = image_paths("test"), image_paths("test", True)
if not all((train_cabai, train_non, val_cabai, val_non, test_cabai, test_non)):
    raise ValueError("Cabai dan Bukan Cabai harus ada pada train, val, dan test.")

steps_train = math.ceil(len(train_cabai) / BATCH_SIZE)
steps_val = math.ceil(max(len(val_cabai), len(val_non)) / BATCH_SIZE)
train_ds = balanced_stream(train_cabai, train_non, training=True)
val_ds = balanced_stream(val_cabai, val_non)

source_model = load_model("model/model_cabai.h5")
base = next((layer for layer in source_model.layers if "mobilenetv2" in layer.name.lower()), None)
if base is None:
    raise ValueError("Base MobileNetV2 tidak ditemukan pada model diagnosis.")
base.trainable = True
for layer in base.layers[:max(0, len(base.layers) - 30)]:
    layer.trainable = False

gate = models.Sequential([
    base,
    layers.GlobalAveragePooling2D(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.4),
    layers.Dense(1, activation="sigmoid"),
])
gate.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=5e-5),
    loss="binary_crossentropy",
    metrics=[tf.keras.metrics.BinaryAccuracy(name="accuracy"),
             tf.keras.metrics.Recall(name="cabai_recall"),
             tf.keras.metrics.Precision(name="cabai_precision")],
)
callbacks = [
    tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True),
    tf.keras.callbacks.ModelCheckpoint(GATE_PATH, monitor="val_loss", save_best_only=True),
    tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=1, min_lr=1e-6),
]
print(f"Gate 2 tahap: {len(train_cabai)} foto cabai, {len(train_non)} foto non-cabai")
gate.fit(train_ds, epochs=5, steps_per_epoch=steps_train,
         validation_data=val_ds, validation_steps=steps_val,
         callbacks=callbacks, verbose=1)

gate = load_model(GATE_PATH)
steps_test = math.ceil(max(len(test_cabai), len(test_non)) / BATCH_SIZE)
print("Balanced test metrics:", gate.evaluate(
    balanced_stream(test_cabai, test_non), steps=steps_test, verbose=0))

negative_batch = []
for path in test_non:
    image = tf.keras.utils.load_img(path, target_size=IMAGE_SIZE)
    negative_batch.append(preprocess_input(tf.keras.utils.img_to_array(image)))
negative_probs = gate.predict(np.asarray(negative_batch), verbose=0).ravel()
for path, probability in zip(test_non, negative_probs):
    print(f"NON-CHILI TEST {Path(path).name}: p_cabai={probability:.3f}")
print(f"NON-CHILI RECALL at 0.70 threshold: {np.mean(negative_probs < 0.70):.3f}")
