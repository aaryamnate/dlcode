# ## Experiment 2: Loss functions, optimizers, regularization - Pneumonia from chest X-ray
# Dataset: Kaggle "Chest X-Ray Images (Pneumonia)" (paultimothymooney/chest-xray-pneumonia)
# Expected folder layout: chest_xray/train/{NORMAL,PNEUMONIA}, chest_xray/test/{NORMAL,PNEUMONIA}
# In Colab: upload kaggle.json, then
#   !pip -q install kaggle
#   !mkdir -p ~/.kaggle && cp kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json
#   !kaggle datasets download -d paultimothymooney/chest-xray-pneumonia && unzip -q chest-xray-pneumonia.zip


import tensorflow as tf, pandas as pd, matplotlib.pyplot as plt
from tensorflow import keras
from tensorflow.keras import layers, regularizers

DATA_DIR = "chest_xray"          # <-- adjust if needed
IMG = (128, 128); BATCH = 32

train_ds = keras.utils.image_dataset_from_directory(
    f"{DATA_DIR}/train", image_size=IMG, batch_size=BATCH,
    label_mode="binary", validation_split=0.2, subset="training", seed=42)
val_ds = keras.utils.image_dataset_from_directory(
    f"{DATA_DIR}/train", image_size=IMG, batch_size=BATCH,
    label_mode="binary", validation_split=0.2, subset="validation", seed=42)
test_ds = keras.utils.image_dataset_from_directory(
    f"{DATA_DIR}/test", image_size=IMG, batch_size=BATCH, label_mode="binary")
AUTOTUNE = tf.data.AUTOTUNE
train_ds, val_ds, test_ds = [d.prefetch(AUTOTUNE) for d in (train_ds, val_ds, test_ds)]

def build_cnn(l2=0.0, dropout=0.0, batchnorm=False):
    reg = regularizers.l2(l2) if l2 > 0 else None
    inp = layers.Input(shape=IMG + (3,))
    x = layers.Rescaling(1. / 255)(inp)
    for f in [32, 64, 128]:
        x = layers.Conv2D(f, 3, padding="same", kernel_regularizer=reg)(x)
        if batchnorm: x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
        x = layers.MaxPooling2D()(x)
    x = layers.Flatten()(x)
    x = layers.Dense(128, activation="relu", kernel_regularizer=reg)(x)
    if dropout > 0: x = layers.Dropout(dropout)(x)
    out = layers.Dense(1, activation="sigmoid")(x)
    return keras.Model(inp, out)

def run(name, loss="binary_crossentropy", optimizer="adam", epochs=5, **kw):
    tf.keras.utils.set_random_seed(42)
    model = build_cnn(**kw)
    model.compile(optimizer=optimizer, loss=loss, metrics=["accuracy"])
    h = model.fit(train_ds, validation_data=val_ds, epochs=epochs, verbose=0)
    _, acc = model.evaluate(test_ds, verbose=0)
    print(f"{name:35s} val_acc={h.history['val_accuracy'][-1]:.3f}  test_acc={acc:.3f}")
    return {"experiment": name, "val_acc": h.history["val_accuracy"][-1],
            "test_acc": acc, "history": h.history}

rows = []
print("--- (a) Loss functions (Adam, no regularization) ---")
for loss in ["binary_crossentropy", "mean_squared_error", "hinge"]:
    rows.append(run(f"loss={loss}", loss=loss))

print("--- (b) Optimizers (BCE loss) ---")
opts = {
    "SGD": keras.optimizers.SGD(0.01),
    "SGD+momentum": keras.optimizers.SGD(0.01, momentum=0.9),
    "RMSprop": keras.optimizers.RMSprop(0.001),
    "Adam": keras.optimizers.Adam(0.001),
}
for n, o in opts.items():
    rows.append(run(f"optimizer={n}", optimizer=o))

print("--- (c) Regularization (Adam, BCE) ---")
rows.append(run("reg=none"))
rows.append(run("reg=L2(1e-3)", l2=1e-3))
rows.append(run("reg=Dropout(0.5)", dropout=0.5))
rows.append(run("reg=BatchNorm", batchnorm=True))
rows.append(run("reg=L2+Dropout+BN", l2=1e-3, dropout=0.5, batchnorm=True))

summary = pd.DataFrame(rows)[["experiment", "val_acc", "test_acc"]]
print(summary)
summary.set_index("experiment")[["val_acc", "test_acc"]].plot.barh(figsize=(8, 6))
plt.xlim(0.5, 1); plt.tight_layout(); plt.show()
