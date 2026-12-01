import os
import shutil
import sys
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras import layers, models
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# Output laporan memakai emoji; paksa UTF-8 agar tidak gagal pada console Windows.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

os.chdir(os.path.dirname(os.path.abspath(__file__)))

train_dir = "dataset_cabai_unified/train"
val_dir = "dataset_cabai_unified/val"
test_dir = "dataset_cabai_unified/test"

old_model_path = "model/model_cabai.h5"
unified_model_path = "model/model_cabai_unified.h5"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32

# Model baru wajib memiliki contoh positif dan negatif pada setiap split.
# Folder Bukan Cabai sengaja disiapkan terpisah agar objek non-cabai tidak
# tercampur dengan label penyakit cabai.
negative_class = "Bukan Cabai"
for split_dir in (train_dir, val_dir, test_dir):
    negative_dir = os.path.join(split_dir, negative_class)
    image_count = sum(
        1 for name in os.listdir(negative_dir)
        if os.path.isfile(os.path.join(negative_dir, name))
        and name.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp"))
    ) if os.path.isdir(negative_dir) else 0
    if image_count == 0:
        raise ValueError(
            f"Kelas '{negative_class}' belum memiliki gambar di {negative_dir}. "
            "Tambahkan foto objek non-cabai ke train, val, dan test sebelum melatih ulang."
        )

print("Membuat tf.data pipeline untuk kelas cabai dan bukan cabai...")
raw_train_ds = tf.keras.utils.image_dataset_from_directory(
    train_dir,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=True
)

raw_val_ds = tf.keras.utils.image_dataset_from_directory(
    val_dir,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=False
)

raw_test_ds = tf.keras.utils.image_dataset_from_directory(
    test_dir,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=False
)

class_names = raw_train_ds.class_names
num_classes = len(class_names)
print(f"\nTotal Kelas: {num_classes}")
print("Daftar Kelas:", class_names)

# Beri bobot lebih besar pada kelas dengan contoh lebih sedikit agar
# kelas minoritas tidak kalah selama optimasi.
class_counts = {
    class_name: sum(
        1 for name in os.listdir(os.path.join(train_dir, class_name))
        if os.path.isfile(os.path.join(train_dir, class_name, name))
        and name.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp"))
    )
    for class_name in class_names
}
total_images = sum(class_counts.values())
class_weight = {
    index: total_images / (num_classes * class_counts[class_name])
    for index, class_name in enumerate(class_names)
}
if any(count == 0 for count in class_counts.values()):
    empty_classes = [name for name, count in class_counts.items() if count == 0]
    raise ValueError(f"Kelas training kosong: {empty_classes}")

print("Jumlah gambar per kelas:", class_counts)
print("Bobot kelas:", class_weight)

# Data augmentation
data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal_and_vertical"),
    tf.keras.layers.RandomRotation(0.15),
    tf.keras.layers.RandomZoom(0.15),
    tf.keras.layers.RandomTranslation(0.08, 0.08),
])

train_ds = raw_train_ds.map(
    lambda x, y: (preprocess_input(data_augmentation(x, training=True)), y),
    num_parallel_calls=tf.data.AUTOTUNE
).prefetch(tf.data.AUTOTUNE)

val_ds = raw_val_ds.map(
    lambda x, y: (preprocess_input(x), y),
    num_parallel_calls=tf.data.AUTOTUNE
).prefetch(tf.data.AUTOTUNE)

test_ds = raw_test_ds.map(
    lambda x, y: (preprocess_input(x), y),
    num_parallel_calls=tf.data.AUTOTUNE
).prefetch(tf.data.AUTOTUNE)

# Memuat base model MobileNetV2 yang sudah terlatih
print("\nMemuat pretrained MobileNetV2 base weights...")
old_model = load_model(old_model_path)
base_model = None
for layer in old_model.layers:
    if "mobilenetv2" in layer.name.lower():
        base_model = layer
        break

# Arsitektur model baru untuk 10 kelas
base_model.trainable = True
# Unfreeze 30 layer terakhir
fine_tune_at = max(0, len(base_model.layers) - 30)
for layer in base_model.layers[:fine_tune_at]:
    layer.trainable = False

model = models.Sequential([
    base_model,
    layers.GlobalAveragePooling2D(),
    layers.Dense(256, activation="relu"),
    layers.Dropout(0.4),
    layers.Dense(num_classes, activation="softmax")
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

callbacks = [
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=2,
        min_lr=1e-6,
        verbose=1
    ),
    tf.keras.callbacks.EarlyStopping(
        monitor="val_accuracy",
        patience=3,
        restore_best_weights=True,
        verbose=1
    ),
    tf.keras.callbacks.ModelCheckpoint(
        filepath=unified_model_path,
        monitor="val_accuracy",
        save_best_only=True,
        verbose=1
    )
]

print(f"\nMemulai pelatihan model pada {sum(class_counts.values())} gambar ({num_classes} kelas, maksimum 5 epoch)...")
history = model.fit(
    train_ds,
    epochs=5,
    validation_data=val_ds,
    callbacks=callbacks,
    class_weight=class_weight
)

# Tampilkan Rekap Tabel Nilai Accuracy & Loss per Epoch
print("\n" + "="*68)
print("📊 REKAP LENGKAP ACCURACY & LOSS PER EPOCH (UNTUK LAPORAN):")
print("="*68)
print(f"{'Epoch':<8} | {'Train Loss':<12} | {'Train Acc (%)':<15} | {'Val Loss':<12} | {'Val Acc (%)':<15}")
print("-" * 68)
for i in range(len(history.history['loss'])):
    t_loss = history.history['loss'][i]
    t_acc = history.history['accuracy'][i] * 100
    v_loss = history.history['val_loss'][i]
    v_acc = history.history['val_accuracy'][i] * 100
    print(f"{i+1:<8} | {t_loss:<12.4f} | {t_acc:<15.2f} | {v_loss:<12.4f} | {v_acc:<15.2f}")
print("="*68)

# Evaluasi pada data testing
print("\nMengevaluasi model pada data test gabungan...")
if os.path.exists(unified_model_path):
    best_m = load_model(unified_model_path)
else:
    best_m = model

test_loss, test_acc = best_m.evaluate(test_ds, verbose=1)
print(f"\n🎯 HASIL AKHIR PADA DATA TEST INDEPENDEN:")
print(f"   • Akurasi Testing = {test_acc*100:.2f}%")
print(f"   • Loss Testing    = {test_loss:.4f}")
test_probs = best_m.predict(test_ds, verbose=0)
y_true = np.concatenate([np.argmax(labels.numpy(), axis=1) for _, labels in test_ds])
y_pred = np.argmax(test_probs, axis=1)
print("\nRecall per kelas pada data test:")
for class_index, class_name in enumerate(class_names):
    class_mask = y_true == class_index
    class_total = int(np.sum(class_mask))
    class_correct = int(np.sum(y_pred[class_mask] == class_index))
    recall = (class_correct / class_total * 100.0) if class_total else 0.0
    print(f"   • {class_name}: {class_correct}/{class_total} ({recall:.1f}%)")
print("="*68)

# Simpan sebagai model utama
best_m.save("model/model_cabai.h5")
print("\n✅ Model gabungan berhasil disimpan di model/model_cabai.h5 dan model/model_cabai_unified.h5")
