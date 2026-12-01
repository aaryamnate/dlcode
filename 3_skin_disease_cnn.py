# ## Experiment 3: CNN for skin disease classification (feature extraction, pooling, fine-tuning)
# Dataset (any one works, arranged as class-named sub-folders):
#   - HAM10000 / "Skin Cancer MNIST" / DermNet from Kaggle
#   skin/train/<class_name>/*.jpg   and   skin/test/<class_name>/*.jpg
# If your dataset has no test split, set the folder below and use validation_split.


import tensorflow as tf, matplotlib.pyplot as plt, numpy as np
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

TRAIN_DIR = "skin/train"; TEST_DIR = "skin/test"     # <-- adjust
IMG = (160, 160); BATCH = 32

train_ds = keras.utils.image_dataset_from_directory(
    TRAIN_DIR, image_size=IMG, batch_size=BATCH, validation_split=0.2,
    subset="training", seed=1)
val_ds = keras.utils.image_dataset_from_directory(
    TRAIN_DIR, image_size=IMG, batch_size=BATCH, validation_split=0.2,
    subset="validation", seed=1)
test_ds = keras.utils.image_dataset_from_directory(
    TEST_DIR, image_size=IMG, batch_size=BATCH, shuffle=False)
class_names = train_ds.class_names
NUM_CLASSES = len(class_names)
print(class_names)
train_ds, val_ds, test_ds = [d.prefetch(tf.data.AUTOTUNE) for d in (train_ds, val_ds, test_ds)]

augment = keras.Sequential([layers.RandomFlip("horizontal_and_vertical"),
                            layers.RandomRotation(0.1), layers.RandomZoom(0.1)])

# ---- (A) CNN from scratch; compare MaxPool vs AvgPool ----
def scratch_cnn(pool="max"):
    P = layers.MaxPooling2D if pool == "max" else layers.AveragePooling2D
    inp = layers.Input(shape=IMG + (3,))
    x = augment(inp); x = layers.Rescaling(1. / 255)(x)
    for f in [32, 64, 128]:
        x = layers.Conv2D(f, 3, padding="same", activation="relu")(x)
        x = P()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.4)(x)
    out = layers.Dense(NUM_CLASSES, activation="softmax")(x)
    return keras.Model(inp, out)

hist = {}
for pool in ["max", "avg"]:
    m = scratch_cnn(pool)
    m.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
    hist[f"scratch-{pool}pool"] = m.fit(train_ds, validation_data=val_ds, epochs=10, verbose=0)
    print(pool, "pooling test acc:", m.evaluate(test_ds, verbose=0)[1])

# ---- (B) Transfer learning: feature extraction (frozen base) ----
base = keras.applications.MobileNetV2(input_shape=IMG + (3,), include_top=False,
                                      weights="imagenet")
base.trainable = False
inp = layers.Input(shape=IMG + (3,))
x = augment(inp)
x = keras.applications.mobilenet_v2.preprocess_input(x)
x = base(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
out = layers.Dense(NUM_CLASSES, activation="softmax")(x)
tl = keras.Model(inp, out)
tl.compile(keras.optimizers.Adam(1e-3), "sparse_categorical_crossentropy", metrics=["accuracy"])
hist["feature-extraction"] = tl.fit(train_ds, validation_data=val_ds, epochs=8, verbose=0)
print("Feature extraction test acc:", tl.evaluate(test_ds, verbose=0)[1])

# ---- (C) Fine-tuning: unfreeze top layers with a low learning rate ----
base.trainable = True
for layer in base.layers[:-30]:
    layer.trainable = False
tl.compile(keras.optimizers.Adam(1e-5), "sparse_categorical_crossentropy", metrics=["accuracy"])
hist["fine-tuning"] = tl.fit(train_ds, validation_data=val_ds, epochs=8, verbose=0)
print("Fine-tuned test acc:", tl.evaluate(test_ds, verbose=0)[1])

plt.figure(figsize=(8, 4))
for k, h in hist.items():
    plt.plot(h.history["val_accuracy"], label=k)
plt.xlabel("epoch"); plt.ylabel("val accuracy"); plt.legend(); plt.show()

# ---- Evaluation of final model ----
y_true = np.concatenate([y.numpy() for _, y in test_ds])
y_pred = np.argmax(tl.predict(test_ds, verbose=0), axis=1)
print(classification_report(y_true, y_pred, target_names=class_names))
sns.heatmap(confusion_matrix(y_true, y_pred), annot=True, fmt="d",
            xticklabels=class_names, yticklabels=class_names, cmap="Blues")
plt.xlabel("Predicted"); plt.ylabel("True"); plt.show()

# ---- Feature-map visualisation (feature extraction) ----
sample = next(iter(test_ds))[0][:1]
conv_model = keras.Model(base.input, base.get_layer("block_1_expand_relu").output)
fmaps = conv_model(keras.applications.mobilenet_v2.preprocess_input(sample)).numpy()[0]
fig, axs = plt.subplots(2, 8, figsize=(16, 4))
for i, a in enumerate(axs.ravel()):
    a.imshow(fmaps[:, :, i], cmap="viridis"); a.axis("off")
plt.suptitle("Early-layer feature maps"); plt.show()
