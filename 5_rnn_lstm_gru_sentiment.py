# ## Experiment 5: Sentiment analysis with RNN, Bidirectional RNN, LSTM, GRU (IMDB reviews)


import tensorflow as tf, pandas as pd, matplotlib.pyplot as plt
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences

VOCAB, MAXLEN = 10000, 200
(x_tr, y_tr), (x_te, y_te) = imdb.load_data(num_words=VOCAB)
x_tr = pad_sequences(x_tr, maxlen=MAXLEN); x_te = pad_sequences(x_te, maxlen=MAXLEN)

def build(kind):
    m = keras.Sequential([layers.Input(shape=(MAXLEN,)),
                          layers.Embedding(VOCAB, 64)])
    if kind == "SimpleRNN":        m.add(layers.SimpleRNN(64))
    elif kind == "BiRNN":          m.add(layers.Bidirectional(layers.SimpleRNN(64)))
    elif kind == "LSTM":           m.add(layers.LSTM(64))
    elif kind == "BiLSTM":         m.add(layers.Bidirectional(layers.LSTM(64)))
    elif kind == "GRU":            m.add(layers.GRU(64))
    m.add(layers.Dropout(0.3))
    m.add(layers.Dense(1, activation="sigmoid"))
    m.compile("adam", "binary_crossentropy", metrics=["accuracy"])
    return m

res, hists = {}, {}
for kind in ["SimpleRNN", "BiRNN", "LSTM", "BiLSTM", "GRU"]:
    tf.keras.utils.set_random_seed(42)
    m = build(kind)
    h = m.fit(x_tr, y_tr, epochs=5, batch_size=128, validation_split=0.2, verbose=0)
    loss, acc = m.evaluate(x_te, y_te, verbose=0)
    res[kind] = {"params": m.count_params(), "test_acc": acc, "test_loss": loss}
    hists[kind] = h.history
    print(f"{kind:10s} params={m.count_params():>8,}  test_acc={acc:.4f}")

print(pd.DataFrame(res).T)
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for k, h in hists.items():
    ax[0].plot(h["val_accuracy"], label=k); ax[1].plot(h["val_loss"], label=k)
ax[0].set_title("Val accuracy"); ax[1].set_title("Val loss")
for a in ax: a.legend(); a.set_xlabel("epoch")
plt.show()

# Predict on custom text (using last-trained GRU model `m`)
word_index = imdb.get_word_index()
def predict_text(text, model=m):
    ids = [word_index.get(w, 0) + 3 for w in text.lower().split()]
    ids = [i if i < VOCAB else 2 for i in ids]
    p = model.predict(pad_sequences([ids], maxlen=MAXLEN), verbose=0)[0][0]
    return f"{'Positive' if p > 0.5 else 'Negative'} ({p:.2f})"
print(predict_text("this movie was absolutely wonderful and the acting was great"))
print(predict_text("terrible plot boring and a complete waste of time"))
