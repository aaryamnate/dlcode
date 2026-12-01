# ## Experiment 1: Activation functions (Sigmoid, Tanh, ReLU) in an MLP - Loan approval
# Dataset: https://www.kaggle.com/datasets/itsmesunil/bank-loanmodelling
# Download the CSV from Kaggle and upload it to Colab (left panel > Files),
# then set CSV_PATH below.


import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

CSV_PATH = "Bank_Personal_Loan_Modelling.csv"   # <-- change to your uploaded file name

df = pd.read_csv(CSV_PATH)
# if the file has several sheets/odd names, check df.columns and adjust TARGET
print(df.columns.tolist())
TARGET = "Personal Loan" if "Personal Loan" in df.columns else "Loan_Status"

df = df.drop(columns=[c for c in ["ID", "Loan_ID"] if c in df.columns])
df = df.dropna()
y = df[TARGET]
if y.dtype == object:                       # e.g. 'Y'/'N'
    y = (y.astype(str).str.upper().str[0] == "Y").astype(int)
X = pd.get_dummies(df.drop(columns=[TARGET]), drop_first=True).astype("float32")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

def build_mlp(activation, input_dim):
    model = keras.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(64, activation=activation),
        layers.Dense(32, activation=activation),
        layers.Dense(16, activation=activation),
        layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model

results, histories = {}, {}
for act in ["sigmoid", "tanh", "relu"]:
    tf.keras.utils.set_random_seed(42)
    m = build_mlp(act, X_train.shape[1])
    h = m.fit(X_train, y_train, epochs=50, batch_size=32,
              validation_split=0.2, verbose=0)
    pred = (m.predict(X_test, verbose=0) > 0.5).astype(int).ravel()
    results[act] = accuracy_score(y_test, pred)
    histories[act] = h.history
    print(f"\n=== {act.upper()} === test accuracy: {results[act]:.4f}")
    print(classification_report(y_test, pred, target_names=["Rejected", "Approved"]))

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for act, h in histories.items():
    ax[0].plot(h["val_loss"], label=act)
    ax[1].plot(h["val_accuracy"], label=act)
ax[0].set_title("Validation loss"); ax[1].set_title("Validation accuracy")
for a in ax: a.set_xlabel("epoch"); a.legend()
plt.show()
print(pd.Series(results, name="Test accuracy"))
