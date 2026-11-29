import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM
from tensorflow.keras.layers import Dense

# -----------------------
# Load Dataset
# -----------------------

df = pd.read_csv("workload_90.csv")

data = df["rps"].values.reshape(-1, 1)

# -----------------------
# Normalize
# -----------------------

scaler = MinMaxScaler()

data_scaled = scaler.fit_transform(data)

# -----------------------
# Sequence Creation
# -----------------------

window = 5

X = []
y = []

for i in range(window, len(data_scaled)):
    X.append(data_scaled[i-window:i, 0])
    y.append(data_scaled[i, 0])

X = np.array(X)
y = np.array(y)

X = X.reshape((X.shape[0], X.shape[1], 1))

# -----------------------
# Train/Test Split
# -----------------------

train_size = int(len(X) * 0.8)

X_train = X[:train_size]
X_test = X[train_size:]

y_train = y[:train_size]
y_test = y[train_size:]

# -----------------------
# Model
# -----------------------

model = Sequential()

model.add(
    LSTM(
        50,
        activation="relu",
        input_shape=(window,1)
    )
)

model.add(Dense(1))

model.compile(
    optimizer="adam",
    loss="mse"
)

# -----------------------
# Train
# -----------------------

model.fit(
    X_train,
    y_train,
    epochs=50,
    verbose=1
)

# -----------------------
# Predict
# -----------------------

predictions = model.predict(X_test)

predictions = scaler.inverse_transform(predictions)

actual = scaler.inverse_transform(
    y_test.reshape(-1,1)
)

# -----------------------
# Metrics
# -----------------------

mae = mean_absolute_error(
    actual,
    predictions
)

rmse = np.sqrt(
    mean_squared_error(
        actual,
        predictions
    )
)

print("\n========== LSTM ==========")
print(f"MAE(Mean Absolute Error)  : {mae:.2f}")
print(f"RMSE(Root Mean Squared Error) : {rmse:.2f}")

# -----------------------
# Graph
# -----------------------

plt.figure(figsize=(12,5))

plt.plot(
    actual,
    label="Actual"
)

plt.plot(
    predictions,
    label="Forecast"
)

plt.title("LSTM Forecast")
plt.xlabel("Test Samples")
plt.ylabel("RPS")

plt.legend()

plt.savefig(
    "lstm_forecast.png"
)

plt.show()
