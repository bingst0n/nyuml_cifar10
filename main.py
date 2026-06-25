import json

from tensorflow.keras import callbacks, datasets, layers, models
import numpy as np
import matplotlib.pyplot as plt

(train_images, train_labels), (test_images, test_labels) = datasets.cifar10.load_data()

class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck']

data_augmentation = models.Sequential([
    layers.RandomFlip('horizontal'),   # no vertical flip to preserve reality
    layers.RandomRotation(0.05),
    layers.RandomZoom(0.1),
], name='data_augmentation')

model = models.Sequential([
    layers.Input(shape=(32, 32, 3)),

    data_augmentation,           # augment first on 0-255 pixels
    layers.Rescaling(1./255),    # normalize once \in [0, 1]

    # Block 1
    layers.Conv2D(32, 3, padding='same', use_bias=False), # 32 learned 3x3 kernels are convolved with the image
    layers.BatchNormalization(),
    layers.LeakyReLU(), # ReLU with slight negative slope to introduce nonlinearity
    layers.Conv2D(32, 3, padding='same', use_bias=False),
    layers.BatchNormalization(),
    layers.LeakyReLU(),
    layers.MaxPooling2D(), #
    layers.Dropout(0.2), # randomly kills the effect of 20% of neurons


    # Block 2
    layers.Conv2D(64, 3, padding='same', use_bias=False),
    layers.BatchNormalization(),
    layers.LeakyReLU(),
    layers.Conv2D(64, 3, padding='same', use_bias=False),
    layers.BatchNormalization(),
    layers.LeakyReLU(),
    layers.MaxPooling2D(),
    layers.Dropout(0.3),

    # Block 3
    layers.Conv2D(128, 3, padding='same', use_bias=False),
    layers.BatchNormalization(),
    layers.LeakyReLU(),
    layers.Conv2D(128, 3, padding='same', use_bias=False),
    layers.BatchNormalization(),
    layers.LeakyReLU(),
    layers.MaxPooling2D(),
    layers.Dropout(0.4),

    # Classifier head
    layers.Flatten(),                       # 4*4*128 = 2048
    layers.Dense(128, use_bias=False),
    layers.BatchNormalization(),
    layers.LeakyReLU(),
    layers.Dropout(0.5),
    layers.Dense(10, activation='softmax'),
])

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

model.summary()

# safety net: keep the best model (by val accuracy) as training runs,
# so an interrupted run still leaves a usable model on disk
checkpoint = callbacks.ModelCheckpoint('cifar10_best.keras',
                                       monitor='val_accuracy',
                                       save_best_only=True)

history = model.fit(train_images, train_labels, epochs=30, batch_size=64,
                    validation_data=(test_images, test_labels),
                    callbacks=[checkpoint])

# save the final model once training completes
model.save('cifar10_model.keras')

# save the training history so the curves can be replotted without retraining
with open('history.json', 'w') as f:
    json.dump({k: [float(x) for x in v] for k, v in history.history.items()}, f)


def plot_history(history, title=''):
    acc = history.history['accuracy']
    val_acc = history.history['val_accuracy']
    loss = history.history['loss']
    val_loss = history.history['val_loss']
    epochs = range(1, len(acc) + 1)

    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    ax[0].plot(epochs, acc, 'o-', label='train')
    ax[0].plot(epochs, val_acc, 'o-', label='validation')
    ax[0].set_title('Accuracy ' + title); ax[0].set_xlabel('epoch')
    ax[0].set_ylabel('accuracy'); ax[0].legend(); ax[0].grid(True)
    ax[1].plot(epochs, loss, 'o-', label='train')
    ax[1].plot(epochs, val_loss, 'o-', label='validation')
    ax[1].set_title('Loss ' + title); ax[1].set_xlabel('epoch')
    ax[1].set_ylabel('loss'); ax[1].legend(); ax[1].grid(True)
    plt.show()

plot_history(history, '(CIFAR-10 CNN)')


test_loss, test_acc = model.evaluate(test_images, test_labels)
print(f"Test accuracy: {test_acc:.3f}")


preds = model.predict(test_images[:9])

plt.figure(figsize=(12, 12))
for i in range(9):
    plt.subplot(3, 3, i + 1)
    plt.imshow(test_images[i].astype("uint8"))
    pred_label = class_names[int(np.argmax(preds[i]))]
    true_label = class_names[int(test_labels[i])]
    color = 'green' if pred_label == true_label else 'red'
    plt.title(f"pred: {pred_label}\ntrue: {true_label}", color=color)
    plt.axis("off")
plt.show()
