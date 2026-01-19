import time
import joblib
import numpy as np
import tensorflow as tf

from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.compose import TransformedTargetRegressor

from scikeras.wrappers import KerasRegressor

#
# # -------------------------
# # 1) data
# # -------------------------
# X = np.array([[1],[2],[3],[4],[5],[6],[7],[8],[9]], dtype=float)
# y = np.array([60,65,70,75,80,85,90,92,95], dtype=float)   # חשוב: 1D ל sklearn
#

# -------------------------
# 2) keras model factory
# -------------------------
def build_model():
    model = Sequential([
        Dense(1, activation="linear", input_shape=(1,))
    ])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.05),
        loss="mse"
    )
    return model

#
# # -------------------------
# # 3) pipeline: X scaler + ANN
# # -------------------------
# x_and_ann = Pipeline([
#     ("x_scaler", StandardScaler()),
#     ("ann", KerasRegressor(
#         model=build_model,
#         epochs=800,
#         verbose=0,
#         random_state=42
#     ))
# ])
#
# # -------------------------
# # 4) full pipeline: scale y automatically too
# #    Predict original scale
# # -------------------------
# full_model = TransformedTargetRegressor(
#     regressor=x_and_ann,
#     transformer=StandardScaler()
# )
#
#
# # -------------------------
# # 5) train + timer
# # -------------------------
# full_model.fit(X, y)
#
#
# # -------------------------
# # 6) predict (no manual inverse needed)
# # -------------------------
# pred_train = full_model.predict(X)
# for h, p in zip(X.ravel(), pred_train.ravel()):
#     print(f"hours={int(h)} -> predicted score≈ {p:.1f}")
#
#
# # -------------------------
# # 7) save + load
# # -------------------------
# joblib.dump(full_model, "ann_pipeline.pkl")
# print("\nSaved: ann_pipeline.pkl")

loaded_model = joblib.load("ann_pipeline.pkl")
print("Loaded model ok")


# -------------------------
# 8) predict with loaded model
# -------------------------
print("\nPredict with loaded model")
print("hours=5 ->", float(loaded_model.predict([[5]])))


# -------------------------
# 9) hours needed for score=100
#     y_s = w * x_s + b
# -------------------------
target = 100.0

# y scaler fitted inside TransformedTargetRegressor
y_scaler = loaded_model.transformer_
target_s = float(y_scaler.transform([[target]])[0, 0])

# get x scaler from pipeline
x_scaler = loaded_model.regressor_.named_steps["x_scaler"]

# get trained keras model from scikeras wrapper
ann_wrapper = loaded_model.regressor_.named_steps["ann"]
keras_model = ann_wrapper.model_

w, b = keras_model.layers[0].get_weights()
w = float(w[0, 0])
b = float(b[0])

# solve for scaled x
x_needed_s = (target_s - b) / w

# inverse scale back to original hours
hours_needed = float(x_scaler.inverse_transform([[x_needed_s]])[0, 0])

print(f"\nHours needed for score {target:.0f} ≈ {hours_needed:.2f}")
