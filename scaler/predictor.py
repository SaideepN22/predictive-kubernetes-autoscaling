import os
import time

# -----------------------
# TensorFlow Warning Suppression
# -----------------------

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import warnings
warnings.filterwarnings("ignore")

import logging
logging.getLogger("tensorflow").setLevel(logging.ERROR)

import tensorflow as tf
tf.get_logger().setLevel("ERROR")

import requests
import numpy as np
import subprocess

from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler

# -----------------------
# Config
# -----------------------

PROM_URL = "http://localhost:9090/api/v1/query"
QUERY = "sum(rate(flask_http_request_total[30s]))"

SEQ_LEN = 20

DEPLOYMENT_NAME = "student-app-deployment"

# -----------------------
# Load Trained Model
# -----------------------

model = load_model(
    "../models/lstm_model.keras"
)

# -----------------------
# Replica Mapping
# -----------------------

def calculate_replicas(predicted_rps):

    if predicted_rps <= 25:
        return 1

    elif predicted_rps <= 45:
        return 2

    elif predicted_rps <= 65:
        return 3

    elif predicted_rps <= 85:
        return 4

    else:
        return 5

# -----------------------
# Current Replica Count
# -----------------------

def get_current_replicas():

    result = subprocess.check_output(
        [
            "kubectl",
            "get",
            "deployment",
            DEPLOYMENT_NAME,
            "-o",
            "jsonpath={.spec.replicas}"
        ]
    )

    return int(
        result.decode().strip()
    )

# -----------------------
# Scale Deployment
# -----------------------

def scale_deployment(replicas):

    subprocess.run(
        [
            "kubectl",
            "scale",
            "deployment",
            DEPLOYMENT_NAME,
            f"--replicas={replicas}"
        ],
        check=True
    )

# -----------------------
# Collect Recent RPS Values
# -----------------------

rps_values = []

print("\nCollecting RPS values...\n")

while len(rps_values) < SEQ_LEN:

    try:

        response = requests.get(
            PROM_URL,
            params={"query": QUERY},
            timeout=10
        )

        data = response.json()

        result = data["data"]["result"]

        if len(result) == 0:

            print(
                f"{len(rps_values)+1}/{SEQ_LEN} "
                f"-> No Prometheus data"
            )

            time.sleep(5)
            continue

        value = float(
            result[0]["value"][1]
        )

        rps_values.append(
            value
        )

        print(
            f"{len(rps_values)}/{SEQ_LEN} "
            f"-> {value:.2f} RPS"
        )

        if len(rps_values) < SEQ_LEN:
            time.sleep(20)

    except Exception as e:

        print(
            f"{len(rps_values)+1}/{SEQ_LEN} "
            f"-> Error: {e}"
        )

        time.sleep(5)

# -----------------------
# Prepare Input
# -----------------------

data = np.array(
    rps_values
).reshape(-1, 1)

scaler = MinMaxScaler()

scaled_data = scaler.fit_transform(
    data
)

X = scaled_data.reshape(
    1,
    SEQ_LEN,
    1
)

# -----------------------
# Predict Next 5 Values
# -----------------------

future_predictions = []

current_window = X.copy()

for _ in range(5):

    pred = model.predict(
        current_window,
        verbose=0
    )

    pred_value = scaler.inverse_transform(
        pred
    )[0][0]

    future_predictions.append(
        pred_value
    )

    new_scaled = pred[0][0]

    current_window = np.append(
        current_window[:, 1:, :],
        [[[new_scaled]]],
        axis=1
    )

# -----------------------
# Scaling Decision
# -----------------------

predicted_rps = max(
    future_predictions
)

required_replicas = calculate_replicas(
    predicted_rps
)

current_replicas = get_current_replicas()

# -----------------------
# Export Metrics
# -----------------------

with open("prediction_metrics.prom", "w") as f:

    f.write(
        f"predicted_rps {predicted_rps}\n"
    )

    f.write(
        f"current_rps {rps_values[-1]}\n"
    )

    f.write(
        f"current_pods {current_replicas}\n"
    )

    f.write(
        f"required_pods {required_replicas}\n"
    )

# -----------------------
# Results
# -----------------------

print("\n========== PREDICTION ==========\n")

print(
    f"Current RPS          : "
    f"{rps_values[-1]:.2f}"
)

for i, value in enumerate(
    future_predictions,
    start=1
):

    print(
        f"Future {i} Prediction : "
        f"{value:.2f}"
    )

print()

print(
    f"Max Predicted RPS    : "
    f"{predicted_rps:.2f}"
)

print(
    f"Current Pods         : "
    f"{current_replicas}"
)

print(
    f"Required Pods        : "
    f"{required_replicas}"
)

# -----------------------
# Scale Up / Down
# -----------------------

if required_replicas != current_replicas:

    print(
        f"\nScaling deployment from "
        f"{current_replicas} "
        f"to "
        f"{required_replicas} pods..."
    )

    scale_deployment(
        required_replicas
    )

    print(
        "Scaling completed."
    )

else:

    print(
        "\nNo scaling required."
    )

print("\nDone.")
