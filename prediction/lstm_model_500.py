import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Input

# -----------------------
# Load Dataset
# -----------------------

df = pd.read_csv("workload_500_clean.csv")

data = df["rps"].values.reshape(-1, 1)

# -----------------------
# Scale Data
# -----------------------

scaler = MinMaxScaler()

scaled_data = scaler.fit_transform(data)

# -----------------------
# Sequence Creation
# -----------------------

sequence_length = 20

X = []
y = []

for i in range(sequence_length, len(scaled_data)):
    X.append(
        scaled_data[
            i-sequence_length:i,
            0
        ]
    )

    y.append(
        scaled_data[
            i,
            0
        ]
    )

X = np.array(X)
y = np.array(y)

X = X.reshape(
    X.shape[0],
    X.shape[1],
    1
)

# -----------------------
# Train/Test Split
# -----------------------

train_size = int(
    len(X) * 0.8
)

X_train = X[:train_size]
X_test = X[train_size:]

y_train = y[:train_size]
y_test = y[train_size:]

# -----------------------
# Build LSTM Model
# -----------------------

model = Sequential([
    Input(shape=(sequence_length, 1)),
    LSTM(64),
    Dense(1)
])

model.compile(
    optimizer="adam",
    loss="mse"
)

# -----------------------
# Train
# -----------------------

history = model.fit(
    X_train,
    y_train,
    epochs=100,
    batch_size=16,
    verbose=1
)

# -----------------------
# Predict
# -----------------------

predictions = model.predict(
    X_test,
    verbose=0
)

predictions = scaler.inverse_transform(
    predictions
)

actual = scaler.inverse_transform(
    y_test.reshape(-1, 1)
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
print(
    f"MAE(Mean Absolute Error)  : "
    f"{mae:.2f}"
)

print(
    f"RMSE(Root Mean Squared Error) : "
    f"{rmse:.2f}"
)

# -----------------------
# Graph
# -----------------------

plt.figure(figsize=(12, 6))

plt.plot(
    actual,
    label="Actual"
)

plt.plot(
    predictions,
    label="Forecast"
)

plt.title(
    "LSTM Forecast (500 Samples)"
)

plt.xlabel("Test Samples")
plt.ylabel("RPS")

plt.legend()

plt.savefig(
    "lstm_forecast_500.png"
)

plt.show()
