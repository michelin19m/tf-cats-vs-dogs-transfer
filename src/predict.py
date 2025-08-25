import argparse
import tensorflow as tf
from tensorflow import keras
from PIL import Image, ImageOps
import numpy as np
import os
import matplotlib.pyplot as plt

CLASS_NAMES = ["cat", "dog"]

def load_image(path, img_size):
    """Load image, resize with padding to keep aspect ratio, normalize and add batch dim"""
    img = Image.open(path).convert("RGB")
    img = ImageOps.fit(img, (img_size, img_size), Image.Resampling.LANCZOS)
    arr = np.array(img).astype("float32") / 255.0
    return np.expand_dims(arr, axis=0), img

def predict_image(model, path, img_size):
    x, img_display = load_image(path, img_size)
    prob = float(model.predict(x, verbose=0)[0][0])
    cls = 1 if prob >= 0.5 else 0
    confidence = prob if cls == 1 else (1 - prob)
    return cls, confidence, img_display

def show_prediction(img, cls, confidence):
    plt.imshow(img)
    plt.axis("off")
    plt.title(f"Prediction: {CLASS_NAMES[cls]} ({confidence:.2%})")
    plt.show()

def main():
    parser = argparse.ArgumentParser(description="Predict cat vs dog for images.")
    parser.add_argument("path", type=str, help="Path to an image or folder of images")
    parser.add_argument("--img-size", type=int, default=160)
    parser.add_argument("--model-path", type=str, default="models/best.keras")
    args = parser.parse_args()

    if not os.path.exists(args.model_path):
        raise SystemExit(f"Model not found at {args.model_path}. Train first.")

    model = keras.models.load_model(args.model_path)

    paths = []
    if os.path.isdir(args.path):
        for fname in os.listdir(args.path):
            if fname.lower().endswith((".jpg", ".jpeg", ".png")):
                paths.append(os.path.join(args.path, fname))
    else:
        paths = [args.path]

    for p in paths:
        cls, confidence, img_display = predict_image(model, p, args.img_size)
        print(f"{os.path.basename(p)} → Predicted: {CLASS_NAMES[cls]} (confidence {confidence:.2%})")
        show_prediction(img_display, cls, confidence)

if __name__ == "__main__":
    main()
