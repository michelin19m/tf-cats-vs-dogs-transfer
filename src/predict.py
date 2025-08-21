
import argparse
import tensorflow as tf
from tensorflow import keras
from PIL import Image
import numpy as np
import os

CLASS_NAMES = ["cat", "dog"]  # assumes 0 = cat, 1 = dog

def load_image(path, img_size):
    img = Image.open(path).convert("RGB").resize((img_size, img_size))
    arr = np.array(img).astype("float32") / 255.0
    return np.expand_dims(arr, axis=0)

def main():
    parser = argparse.ArgumentParser(description="Predict cat vs dog for an image.")
    parser.add_argument("image_path", type=str, help="Path to an image file")
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--model-path", type=str, default="models/best.keras")
    args = parser.parse_args()

    if not os.path.exists(args.model_path):
        raise SystemExit(f"Model not found at {args.model_path}. Train first.")

    model = keras.models.load_model(args.model_path)
    x = load_image(args.image_path, args.img_size)
    prob = float(model.predict(x, verbose=0)[0][0])
    cls = 1 if prob >= 0.5 else 0
    confidence = prob if cls == 1 else (1 - prob)
    print(f"Predicted: {CLASS_NAMES[cls]} (confidence {confidence:.2%})")

if __name__ == "__main__":
    main()
