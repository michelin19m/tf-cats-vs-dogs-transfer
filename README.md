
# Cats vs Dogs — Transfer Learning (TensorFlow/Keras)

Train a real image classifier (cats 🐱 vs dogs 🐶) on your Mac (Apple Silicon ready: M1/M2/M3/M4). 
Uses **TensorFlow + Keras** with **transfer learning** (EfficientNet) and **TensorFlow Datasets**.

## Quick Start (macOS Apple Silicon)

```bash
# 1) Create env
conda create -n tfcd python=3.11 -y
conda activate tfcd

# 2) Install deps (Apple Silicon)
pip install -r requirements.txt

# 3) (Optional) Verify Metal acceleration is visible
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"

# 4) Train (first run downloads dataset ~800MB)
python src/train.py --epochs 5 --batch-size 64 --img-size 224

# 5) Predict on your own image
python src/predict.py path/to/your_image.jpg --model-path models/best.keras
```

> If you don't have `conda`, install [Miniforge](https://github.com/conda-forge/miniforge).

## What This Project Does

- Loads the **Cats vs Dogs** dataset from **TensorFlow Datasets** (`tfds`)
- Builds a transfer learning model with **EfficientNetB0**
- Trains in two phases: **frozen base** → **fine-tune**
- Saves the best model to `models/best.keras`
- Includes a `predict.py` script for classifying your own images

## Repo Structure

```
.
├── data/                 # (placeholder) put custom images here if you want
├── models/               # trained models saved here
├── src/
│   ├── train.py          # training script
│   └── predict.py        # inference on your own images
├── requirements.txt
├── .gitignore
└── README.md
```

## Training Options

```bash
python src/train.py   --epochs 10   --freeze-epochs 3   --batch-size 64   --img-size 224   --lr 1e-3   --model-name EfficientNetB0   --patience 3
```

## Push to GitHub

```bash
# From this folder:
git init
git add -A
git commit -m "Initial commit: cats vs dogs transfer learning (TensorFlow/Keras)"
git branch -M main
# create a new repo on GitHub named tf-cats-vs-dogs-transfer, then:
git remote add origin https://github.com/<your-username>/tf-cats-vs-dogs-transfer.git
git push -u origin main
```

## Notes

- First run will download the dataset via `tfds` (~800MB). Cache is reused next runs.
- Apple Silicon users should prefer `tensorflow-macos` + `tensorflow-metal` (already in `requirements.txt`).
- Works on CPU too, but slower.
- To try your **own dataset**, place images in folders like:
  ```
  data/
    cats/  (your cat images)
    dogs/  (your dog images)
  ```
  Then add `--use-local-data` to `train.py` (see script help).

## License
MIT
