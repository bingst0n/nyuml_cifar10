# CIFAR-10 Image Classifier

A convolutional neural network that classifies 32×32 colour images from the
[CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) dataset into 10
categories — airplane, automobile, bird, cat, deer, dog, frog, horse, ship,
truck. Built with TensorFlow/Keras and trained on the Apple Silicon GPU via the
`tensorflow-metal` plugin.

## Results

Trained for 30 epochs (Adam, batch size 64) with on-the-fly data augmentation,
then evaluated on the 10,000-image test set:

| Model | Test accuracy | Test loss |
|-------|---------------|-----------|
| `cifar10_best.keras` — best epoch (highest val accuracy) | **83.8%** | 0.481 |
| `cifar10_model.keras` — final epoch | 78.5% | 0.665 |

The best-checkpoint model beats the final-epoch model by ~5 points: the last few
epochs overfit slightly, which is exactly why the best epoch is saved
separately. **Use `cifar10_best.keras`.**

Training ran on an **Apple M5 Pro GPU** (Metal).

## Model architecture

A ~552K-parameter CNN (551K trainable). The full layer-by-layer summary is in
[`log.txt`](log.txt).

- **Input** — 32×32×3, raw 0–255 pixels
- **Data augmentation** (training only) — random horizontal flip, ±5% rotation,
  ±10% zoom
- **Rescaling** — 1/255, applied *inside* the model so it consumes raw `uint8`
  images
- **3 convolutional blocks** — 32, 64, then 128 filters. Each block is two
  `Conv2D(3×3, padding="same")` → `BatchNorm` → `LeakyReLU`, followed by
  `MaxPooling2D` and `Dropout` (0.2 / 0.3 / 0.4)
- **Classifier head** — `Flatten` → `Dense(128)` → `BatchNorm` → `LeakyReLU` →
  `Dropout(0.5)` → `Dense(10, softmax)`

Loss is `sparse_categorical_crossentropy` (integer labels); optimizer is Adam.

## Project structure

```
main.py              build, train, evaluate, and visualise the model
predict_samples.py   load the saved model and show predictions on random test images
requirements.txt     pinned dependencies (see "Setup")
cifar10_best.keras   best model (highest validation accuracy) — recommended
cifar10_model.keras  final-epoch model
log.txt              captured model summary
```

## Setup

Requires **Python 3.11** on an Apple Silicon Mac.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> **Why the versions are pinned.** `tensorflow-metal` does not constrain the
> TensorFlow version, so a plain `pip install tensorflow tensorflow-metal` pulls
> the newest TensorFlow, which the Metal plugin then fails to load
> (`Library not loaded: @rpath/_pywrap_tensorflow_internal.so`).
> `tensorflow==2.18.0` + `tensorflow-metal==1.2.0` is the known-good pair.

## Usage

**Train** — builds the model, trains for 30 epochs, and writes
`cifar10_best.keras`, `cifar10_model.keras`, and `history.json`. It also shows
the training curves and a sample prediction grid at the end.

```bash
python main.py
```

**Predict on random test images** — pops up a 3×3 grid of 9 random test images
with predicted vs. true labels (green = correct, red = wrong). Re-run for a
fresh sample, or pass a number to show several grids in a row:

```bash
python predict_samples.py        # one grid of 9 random images
python predict_samples.py 3      # three grids
```

**Evaluate a saved model** on the test set:

```python
from tensorflow.keras import datasets, models

(_, _), (test_images, test_labels) = datasets.cifar10.load_data()
model = models.load_model('cifar10_best.keras')
loss, acc = model.evaluate(test_images, test_labels)
print(f"accuracy={acc:.3f}")
```

## Notes

- **Feed raw images.** Because rescaling lives inside the model, pass the
  original `uint8` (0–255) images to `fit` / `evaluate` / `predict` — don't
  divide by 255 first, or you'll double-scale and tank the accuracy.
- **GPU confirmation.** Every run prints `Metal device set to: Apple M5 Pro`,
  confirming training is on the GPU rather than the CPU.
- **Speed expectations.** For a small 32×32 model like this, the Metal GPU's
  per-op overhead means the speedup over CPU is modest; the larger wins come
  with bigger models and images.
