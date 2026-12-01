# ## Experiment 7: Explainability with SHAP and LIME
# Deep-learning (Keras MLP) model on the Breast Cancer dataset (built into scikit-learn).
# (You can also reuse the loan data from Experiment 1.)


# Run once in terminal: pip install shap lime


import numpy as np, pandas as pd, shap, matplotlib.pyplot as plt
from lime.lime_tabular import LimeTabularExplainer
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow import keras
from tensorflow.keras import layers

data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names); y = data.target
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
sc = StandardScaler().fit(X_tr)
Xtr_s, Xte_s = sc.transform(X_tr), sc.transform(X_te)

model = keras.Sequential([layers.Input(shape=(Xtr_s.shape[1],)),
                          layers.Dense(32, activation="relu"),
                          layers.Dense(16, activation="relu"),
                          layers.Dense(1, activation="sigmoid")])
model.compile("adam", "binary_crossentropy", metrics=["accuracy"])
model.fit(Xtr_s, y_tr, epochs=60, batch_size=16, validation_split=0.2, verbose=0)
print("Test accuracy:", model.evaluate(Xte_s, y_te, verbose=0)[1])

predict_pos = lambda a: model.predict(a, verbose=0).ravel()            # P(benign)
predict_both = lambda a: np.column_stack([1 - predict_pos(a), predict_pos(a)])

# ---------------- SHAP ----------------
background = shap.kmeans(Xtr_s, 10)
explainer = shap.KernelExplainer(predict_pos, background)
sample = Xte_s[:50]
shap_values = explainer.shap_values(sample)
shap_values = np.array(shap_values).reshape(sample.shape)

print("SHAP global summary (beeswarm):")
shap.summary_plot(shap_values, sample, feature_names=data.feature_names)
print("SHAP global feature importance (bar):")
shap.summary_plot(shap_values, sample, feature_names=data.feature_names, plot_type="bar")

print("SHAP local explanation for one patient (waterfall):")
ev = float(np.ravel(explainer.expected_value)[0])
shap.plots.waterfall(shap.Explanation(values=shap_values[0], base_values=ev,
                                      data=sample[0], feature_names=list(data.feature_names)))

# ---------------- LIME ----------------
lime_exp = LimeTabularExplainer(Xtr_s, feature_names=data.feature_names,
                                class_names=data.target_names, mode="classification")
i = 0
exp = lime_exp.explain_instance(Xte_s[i], predict_both, num_features=10)
print("True label:", data.target_names[y_te[i]],
      "| Model P(benign) =", round(float(predict_pos(Xte_s[i:i+1])[0]), 3))
exp.as_pyplot_figure(); plt.tight_layout(); plt.show()
print(exp.as_list())
# In a notebook you can also show:  exp.show_in_notebook()
