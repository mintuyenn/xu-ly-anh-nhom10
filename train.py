import tensorflow as tf
import tensorflow_datasets as tfds
import numpy as np
import matplotlib.pyplot as plt
import json
import os

tf.random.set_seed(42)

# =========================================================
# 1. Tiền xử lý EMNIST
# =========================================================
def preprocess(image, label):
    # Dữ liệu EMNIST gốc bị xoay -> transpose
    image = tf.image.transpose(image)
    image = tf.cast(image, tf.float32) / 255.0
    image = tf.expand_dims(image, -1)  # (28,28,1)
    return image, label

def load_emnist():
    print("🔄 Loading EMNIST (byclass)...")
    (ds_train, ds_test), ds_info = tfds.load(
        "emnist/byclass",
        split=["train", "test"],
        as_supervised=True,
        with_info=True
    )

    num_classes = ds_info.features['label'].num_classes
    label_map = ds_info.features['label'].names
    print(f"✅ Total classes: {num_classes}")

    BATCH_SIZE = 128

    # --- Train dataset ---
    ds_train = ds_train.map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)
    ds_train = ds_train.cache().shuffle(10000).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

    # --- Test dataset ---
    ds_test = ds_test.map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)
    ds_test = ds_test.batch(BATCH_SIZE).cache().prefetch(tf.data.AUTOTUNE)

    return ds_train, ds_test, num_classes, label_map

# =========================================================
# 2. CNN PRO
# =========================================================
def build_model(num_classes):
    model = tf.keras.Sequential([
        tf.keras.layers.Conv2D(64, (3,3), activation='relu', padding='same', input_shape=(28,28,1)),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Conv2D(64, (3,3), activation='relu', padding='same'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D(),

        tf.keras.layers.Conv2D(128, (3,3), activation='relu', padding='same'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Conv2D(128, (3,3), activation='relu', padding='same'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D(),

        tf.keras.layers.Conv2D(256, (3,3), activation='relu', padding='same'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D(),

        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(256, activation='relu'),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.4),

        tf.keras.layers.Dense(num_classes, activation='softmax')
    ])
    return model

# =========================================================
# 3. Train model + callbacks
# =========================================================
def main():
    train_ds, test_ds, num_classes, label_map = load_emnist()

    model = build_model(num_classes)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(0.001),
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    model.summary()

    # --- Callbacks thông minh ---
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, min_lr=1e-6, verbose=1)
    ]

    print("\n🚀 Training...")
    history = model.fit(
        train_ds,
        validation_data=test_ds,
        epochs=30,
        callbacks=callbacks,
        verbose=1
    )

    print("\n✅ Evaluating test set...")
    loss, acc = model.evaluate(test_ds)
    print(f"🎯 Test Accuracy: {acc*100:.2f}%")

    # --- Lưu model .h5 chuẩn GUI ---
    model_filename = "emnist_cnn_model.h5"
    model.save(model_filename, include_optimizer=True)
    print(f"\n📁 Model saved as: {model_filename}")

    # --- Lưu label map ---
    with open("emnist_label_map.json", "w", encoding="utf-8") as f:
        json.dump(label_map, f, indent=4, ensure_ascii=False)
    print("📁 Label map saved as: emnist_label_map.json")

    # --- Hiển thị một vài ảnh ---
    plt.figure(figsize=(6,6))
    for i, (img, lbl) in enumerate(train_ds.unbatch().take(9)):
        plt.subplot(3,3,i+1)
        plt.imshow(np.squeeze(img), cmap='gray')
        plt.title(f"{label_map[lbl]}")
        plt.axis('off')
    plt.show()

if __name__ == "__main__":
    main()
