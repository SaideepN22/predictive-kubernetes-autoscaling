import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import pandas as pd
import numpy as np

from sklearn.preprocessing import MinMaxScaler

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM
from tensorflow.keras.layers import Dense
from tensorflow.keras.layers import Input

# -----------------------
# Load Dataset
# -----------------------

df = pd.read_csv(
    "workload_500_clean.csv"
)

data = df["rps"].values.reshape(-1, 1)

# -----------------------
# Scale
# -----------------------

scaler = MinMaxScaler()

scaled_data = scaler.fit_transform(
    data
)

# -----------------------
# Sequence Creation
# -----------------------

SEQ_LEN = 20

X = []
y = []

for i in range(
    SEQ_LEN,
    len(scaled_data)
):
    X.append(
        scaled_data[
            i-SEQ_LEN:i,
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
# Build Model
# -----------------------

model = Sequential([
    Input(shape=(SEQ_LEN,1)),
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

model.fit(
    X,
    y,
    epochs=100,
    batch_size=16,
    verbose=1
)

# -----------------------
# Save Model
# -----------------------

model.save(
    "../models/lstm_model.keras"
)

print("\nModel saved successfully")
