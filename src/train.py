
import argparse
import os
import tensorflow as tf
import tensorflow_datasets as tfds
from tensorflow import keras
from tensorflow.keras import layers

AUTOTUNE = tf.data.AUTOTUNE

def parse_args():
    p = argparse.ArgumentParser(description="Train cats vs dogs classifier with transfer learning (Keras).")
    p.add_argument("--epochs", type=int, default=8, help="Total training epochs (including fine-tune).")
    p.add_argument("--freeze-epochs", type=int, default=3, help="Epochs with base model frozen before fine-tuning.")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--model-name", type=str, default="EfficientNetB0",
                   choices=["EfficientNetB0", "MobileNetV2"])
    p.add_argument("--patience", type=int, default=3, help="EarlyStopping patience.")
    p.add_argument("--model-dir", type=str, default="models")
    p.add_argument("--model-path", type=str, default="models/best.keras")
    p.add_argument("--use-local-data", action="store_true",
                   help="Use ./data/<class_name>/* instead of TFDS cats_vs_dogs.")
    p.add_argument("--data-dir", type=str, default="data", help="Local data directory (if --use-local-data).")
    return p.parse_args()

def build_datasets(img_size, batch_size, use_local, data_dir):
    if use_local:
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
        test_ds = val_ds.take(1)  # simple split
    else:
        (trainval, test), info = tfds.load(
            "cats_vs_dogs",
            split=["train[:90%]", "train[90%:]"],
            as_supervised=True,
            with_info=True,
        )
        # Split train into train/val
        train = trainval.take(int(0.9 * info.splits["train"].num_examples * 0.9))
        val = trainval.skip(int(0.9 * info.splits["train"].num_examples * 0.9))

        def preprocess(image, label):
            image = tf.image.resize(image, (img_size, img_size))
            image = tf.cast(image, tf.float32) / 255.0
            return image, tf.cast(label, tf.float32)

        train_ds = (train.map(preprocess, num_parallel_calls=AUTOTUNE)
                          .shuffle(1000)
                          .batch(batch_size)
                          .prefetch(AUTOTUNE))
        val_ds = (val.map(preprocess, num_parallel_calls=AUTOTUNE)
                        .batch(batch_size)
                        .prefetch(AUTOTUNE))
        test_ds = (test.map(preprocess, num_parallel_calls=AUTOTUNE)
                         .batch(batch_size)
                         .prefetch(AUTOTUNE))

        # For consistency with local loader, wrap labels as binary
        # (tfds uses 0/1 integers already)
    return train_ds, val_ds, test_ds

def build_model(img_size, base_name="EfficientNetB0"):
    inputs = keras.Input(shape=(img_size, img_size, 3))
    aug = keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.1),
    ], name="augmentation")
    x = aug(inputs)

    if base_name == "EfficientNetB0":
        base = tf.keras.applications.EfficientNetB0(
            include_top=False, weights="imagenet", input_tensor=x
        )
        preprocess = tf.keras.applications.efficientnet.preprocess_input
    else:
        base = tf.keras.applications.MobileNetV2(
            include_top=False, weights="imagenet", input_tensor=x
        )
        preprocess = tf.keras.applications.mobilenet_v2.preprocess_input

    base.trainable = False

    x = layers.Rescaling(255.0)(x)  # undo [0,1] scaling to feed preprocess*
    x = preprocess(x)
    x = base.output
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)
    model = keras.Model(inputs, outputs, name="cats_dogs_transfer")
    return model, base

def main():
    args = parse_args()
    os.makedirs(args.model_dir, exist_ok=True)

    print("TensorFlow:", tf.__version__)
    print("GPUs:", tf.config.list_physical_devices("GPU"))

    train_ds, val_ds, test_ds = build_datasets(
        img_size=args.img_size,
        batch_size=args.batch_size,
        use_local=args.use_local_data,
        data_dir=args.data_dir,
    )

    model, base = build_model(args.img_size, args.model_name)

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

    print(f"Phase 1: training with base frozen for {args.freeze_epochs} epochs...")
    model.fit(train_ds, validation_data=val_ds, epochs=args.freeze_epochs, callbacks=callbacks)

    # Fine-tune: unfreeze a portion of the base
    print("Phase 2: fine-tuning... unfreezing top layers of base model.")
    base.trainable = True
    # Optionally unfreeze last N layers:
    if hasattr(base, "layers"):
        fine_tune_at = max(0, len(base.layers) - 50)
        for layer in base.layers[:fine_tune_at]:
            layer.trainable = False

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=args.lr * 0.1),
        loss="binary_crossentropy",
        metrics=[keras.metrics.BinaryAccuracy(name="acc"),
                 keras.metrics.AUC(name="auc")],
    )

    remaining_epochs = max(0, args.epochs - args.freeze_epochs)
    if remaining_epochs > 0:
        model.fit(train_ds, validation_data=val_ds, epochs=remaining_epochs, callbacks=callbacks)

    print("Evaluating on test set...")
    test_metrics = model.evaluate(test_ds, return_dict=True)
    print("Test metrics:", test_metrics)

    # Save final model as well
    final_path = os.path.join(args.model_dir, "final.keras")
    model.save(final_path)
    print(f"Saved final model to {final_path}")
    print(f"Best model path: {args.model_path}")

if __name__ == "__main__":
    main()
