# ## Experiment 6: GAN (DCGAN) to generate images - MNIST
# Also try Fashion-MNIST (just swap the loader) and compare architectures/training issues.


import tensorflow as tf, numpy as np, matplotlib.pyplot as plt, time
from tensorflow import keras
from tensorflow.keras import layers

(x_train, _), _ = keras.datasets.mnist.load_data()      # or keras.datasets.fashion_mnist
x_train = (x_train.reshape(-1, 28, 28, 1).astype("float32") - 127.5) / 127.5
BUF, BATCH, NOISE = 60000, 128, 100
dataset = tf.data.Dataset.from_tensor_slices(x_train).shuffle(BUF).batch(BATCH, drop_remainder=True)

def make_generator():
    return keras.Sequential([
        layers.Input(shape=(NOISE,)),
        layers.Dense(7 * 7 * 256, use_bias=False), layers.BatchNormalization(), layers.LeakyReLU(0.2),
        layers.Reshape((7, 7, 256)),
        layers.Conv2DTranspose(128, 5, strides=1, padding="same", use_bias=False),
        layers.BatchNormalization(), layers.LeakyReLU(0.2),
        layers.Conv2DTranspose(64, 5, strides=2, padding="same", use_bias=False),
        layers.BatchNormalization(), layers.LeakyReLU(0.2),
        layers.Conv2DTranspose(1, 5, strides=2, padding="same", activation="tanh"),
    ])

def make_discriminator():
    return keras.Sequential([
        layers.Input(shape=(28, 28, 1)),
        layers.Conv2D(64, 5, strides=2, padding="same"), layers.LeakyReLU(0.2), layers.Dropout(0.3),
        layers.Conv2D(128, 5, strides=2, padding="same"), layers.LeakyReLU(0.2), layers.Dropout(0.3),
        layers.Flatten(), layers.Dense(1),
    ])

G, D = make_generator(), make_discriminator()
bce = keras.losses.BinaryCrossentropy(from_logits=True)
g_opt = keras.optimizers.Adam(2e-4, beta_1=0.5)
d_opt = keras.optimizers.Adam(2e-4, beta_1=0.5)

@tf.function
def train_step(real):
    noise = tf.random.normal([tf.shape(real)[0], NOISE])
    with tf.GradientTape() as gt, tf.GradientTape() as dt:
        fake = G(noise, training=True)
        real_out, fake_out = D(real, training=True), D(fake, training=True)
        # label smoothing (0.9) on real helps stabilise training
        d_loss = bce(tf.ones_like(real_out) * 0.9, real_out) + bce(tf.zeros_like(fake_out), fake_out)
        g_loss = bce(tf.ones_like(fake_out), fake_out)
    g_opt.apply_gradients(zip(gt.gradient(g_loss, G.trainable_variables), G.trainable_variables))
    d_opt.apply_gradients(zip(dt.gradient(d_loss, D.trainable_variables), D.trainable_variables))
    return g_loss, d_loss

fixed_noise = tf.random.normal([16, NOISE])
def show(epoch):
    imgs = G(fixed_noise, training=False).numpy()
    fig = plt.figure(figsize=(4, 4))
    for i in range(16):
        plt.subplot(4, 4, i + 1); plt.imshow(imgs[i, :, :, 0] * 0.5 + 0.5, cmap="gray"); plt.axis("off")
    plt.suptitle(f"Epoch {epoch}"); plt.show()

EPOCHS = 30
g_hist, d_hist = [], []
for epoch in range(1, EPOCHS + 1):
    t0 = time.time(); gl, dl = [], []
    for batch in dataset:
        g, d = train_step(batch); gl.append(g.numpy()); dl.append(d.numpy())
    g_hist.append(np.mean(gl)); d_hist.append(np.mean(dl))
    print(f"Epoch {epoch}/{EPOCHS}  G_loss={g_hist[-1]:.3f}  D_loss={d_hist[-1]:.3f}  ({time.time()-t0:.0f}s)")
    if epoch in (1, 5, 10, 20, EPOCHS): show(epoch)

plt.plot(g_hist, label="Generator loss"); plt.plot(d_hist, label="Discriminator loss")
plt.legend(); plt.xlabel("epoch"); plt.title("GAN training curves"); plt.show()
