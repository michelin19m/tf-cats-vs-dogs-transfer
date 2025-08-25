import argparse
import os
import tensorflow as tf
import tensorflow_datasets as tfds
from tensorflow import keras
from tensorflow.keras import layers

AUTOTUNE = tf.data.AUTOTUNE

def parse_args():
    p = argparse.ArgumentParser(description="Train cats vs dogs classifier from scratch (no transfer learning).")
    p.add_argument("--epochs", type=int, default=20, help="Total training epochs.")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--img-size", type=int, default=160)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--patience", type=int, default=5, help="EarlyStopping patience.")
    p.add_argument("--model-dir", type=str, default="models")
    p.add_argument("--model-path", type=str, default="models/best.keras")
    # kept for compatibility with your previous CLI; ignored here but harmless:
    p.add_argument("--freeze-epochs", type=int, default=0)
    p.add_argument("--model-name", type=str, default="ScratchCNN")
    p.add_argument("--use-local-data", action="store_true",
                   help="If set, load from ./data/<class>/* instead of TFDS.")
    p.add_argument("--data-dir", type=str, default="data", help="Local data directory (if --use-local-data).")
    return p.parse_args()

def build_tfds_splits(img_size, batch_size):
    # 80/10/10 split from TFDS, as before
    (train, val, test), info = tfds.load(
        "cats_vs_dogs",
        split=["train[:80%]", "train[80%:90%]", "train[90%:]"],
        as_supervised=True,
        with_info=True,
    )

    def preprocess(image, label):
        image = tf.image.resize(image, (img_size, img_size))
        image = tf.cast(image, tf.float32) / 255.0
        return image, tf.cast(label, tf.float32)

    # Augment only train
    aug = keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.1),
    ])

    def aug_map(image, label):
        image, label = preprocess(image, label)
        image = aug(image, training=True)
        return image, label

    train_ds = (train.map(aug_map, num_parallel_calls=AUTOTUNE)
                     .shuffle(2000)
                     .batch(batch_size)
                     .prefetch(AUTOTUNE))
    val_ds = (val.map(preprocess, num_parallel_calls=AUTOTUNE)
                   .batch(batch_size)
                   .prefetch(AUTOTUNE))
    test_ds = (test.map(preprocess, num_parallel_calls=AUTOTUNE)
                    .batch(batch_size)
                    .prefetch(AUTOTUNE))

    # Display dataset sizes like before
    def n_examples(ds):
        card = tf.data.experimental.cardinality(ds)
        if card == tf.data.INFINITE_CARDINALITY or card == tf.data.UNKNOWN_CARDINALITY:
            # Fallback: approximate by batching through once
            return sum(1 for _ in ds.unbatch().take(10**9))
        return int(card)  # already batched, but we’ll compute element count below if needed

    # Safer: compute from unbatched views
    train_n = sum(1 for _ in train)
    val_n   = sum(1 for _ in val)
    test_n  = sum(1 for _ in test)
    print(f"Dataset sizes — train: {train_n}, val: {val_n}, test: {test_n}")

    return train_ds, val_ds, test_ds

def build_local_splits(img_size, batch_size, data_dir):
    # Optional local folder loader to match your previous flags
    train_ds = tf.keras.preprocessing.image_dataset_from_directory(
        data_dir,
        labels="inferred",
        label_mode="binary",
        image_size=(img_size, img_size),
        validation_split=0.2,
        subset="training",
        seed=42,
        batch_size=batch_size,
    )
    val_ds = tf.keras.preprocessing.image_dataset_from_directory(
        data_dir,
        labels="inferred",
        label_mode="binary",
        image_size=(img_size, img_size),
        validation_split=0.2,
        subset="validation",
        seed=42,
        batch_size=batch_size,
    )
    # Simple test = a copy of val for demonstration (or create your own split)
    test_ds = val_ds.take(1)
    print("Loaded local dataset from:", data_dir)
    return train_ds.prefetch(AUTOTUNE), val_ds.prefetch(AUTOTUNE), test_ds.prefetch(AUTOTUNE)

def build_scratch_cnn(img_size):
    inputs = keras.Input(shape=(img_size, img_size, 3))

    x = layers.Conv2D(32, 3, padding="same")(inputs)
    x = layers.BatchNormalization()(x); x = layers.ReLU()(x)
    x = layers.Conv2D(32, 3, padding="same")(x)
    x = layers.BatchNormalization()(x); x = layers.ReLU()(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Dropout(0.25)(x)

    x = layers.Conv2D(64, 3, padding="same")(x)
    x = layers.BatchNormalization()(x); x = layers.ReLU()(x)
    x = layers.Conv2D(64, 3, padding="same")(x)
    x = layers.BatchNormalization()(x); x = layers.ReLU()(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Dropout(0.25)(x)

    x = layers.Conv2D(128, 3, padding="same")(x)
    x = layers.BatchNormalization()(x); x = layers.ReLU()(x)
    x = layers.Conv2D(128, 3, padding="same")(x)
    x = layers.BatchNormalization()(x); x = layers.ReLU()(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Dropout(0.40)(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu",
                     kernel_regularizer=keras.regularizers.l2(1e-3))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)

    model = keras.Model(inputs, outputs, name="scratch_cnn")
    return model

def main():
    args = parse_args()
    os.makedirs(args.model_dir, exist_ok=True)

    print("TensorFlow:", tf.__version__)
    print("GPUs:", tf.config.list_physical_devices("GPU"))

    if args.use_local_data:
        train_ds, val_ds, test_ds = build_local_splits(args.img_size, args.batch_size, args.data_dir)
    else:
        train_ds, val_ds, test_ds = build_tfds_splits(args.img_size, args.batch_size)

    # === Scratch CNN (no transfer learning) ===
    model = build_scratch_cnn(args.img_size)

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=args.lr),
        loss="binary_crossentropy",
        metrics=[keras.metrics.BinaryAccuracy(name="acc"),
                 keras.metrics.AUC(name="auc")],
    )

    callbacks = [
        keras.callbacks.ModelCheckpoint(args.model_path, save_best_only=True, monitor="val_auc", mode="max"),
        keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=args.patience, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_auc", mode="max", factor=0.5, patience=max(1, args.patience-1)),
    ]

    print(f"Training from scratch for up to {args.epochs} epochs...")
    model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks)

    print("Evaluating on test set...")
    test_metrics = model.evaluate(test_ds, return_dict=True)
    print("Test metrics:", test_metrics)

    final_path = os.path.join(args.model_dir, "final.keras")
    model.save(final_path)
    print(f"Saved final model to {final_path}")
    print(f"Best model path: {args.model_path}")

if __name__ == "__main__":
    main()
