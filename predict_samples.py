"""Visualize the trained CIFAR-10 model on random test images.

Loads the saved model (no retraining) and shows a 3x3 grid of 9 random test
images with predicted vs. true labels (green = correct, red = wrong).

Usage:
    python predict_samples.py        # one grid of 9 random images
    python predict_samples.py 3      # three grids in a row (run it a few times)
"""
import sys

import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras import datasets, models

class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck']

# load once, then predict as many times as we like
model = models.load_model('cifar10_best.keras')
(_, _), (test_images, test_labels) = datasets.cifar10.load_data()


def show_random_predictions(round_num):
    idx = np.random.choice(len(test_images), size=9, replace=False)
    images = test_images[idx]
    preds = model.predict(images, verbose=0)
    pred_labels = preds.argmax(axis=1)
    true_labels = test_labels[idx].flatten()

    correct = int((pred_labels == true_labels).sum())
    print(f"Round {round_num}: {correct}/9 correct")

    plt.figure(figsize=(12, 12))
    for i in range(9):
        plt.subplot(3, 3, i + 1)
        plt.imshow(images[i].astype("uint8"))
        color = 'green' if pred_labels[i] == true_labels[i] else 'red'
        plt.title(f"pred: {class_names[pred_labels[i]]}\ntrue: {class_names[true_labels[i]]}",
                  color=color)
        plt.axis("off")
    plt.suptitle(f"9 random test images (round {round_num})")
    plt.show()


rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 1
for r in range(1, rounds + 1):
    show_random_predictions(r)
