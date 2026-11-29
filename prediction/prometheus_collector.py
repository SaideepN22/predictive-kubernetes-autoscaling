import requests
import pandas as pd
from datetime import datetime
import time
import os

PROM_URL = "http://localhost:9090/api/v1/query"
QUERY = 'sum(rate(flask_http_request_total[30s]))'

SAMPLES = 500
CSV_FILE = "workload.csv"

# Create CSV header
if not os.path.exists(CSV_FILE):
    pd.DataFrame(
        columns=["timestamp", "rps"]
    ).to_csv(
        CSV_FILE,
        index=False
    )

print("Collecting data...")

sample_count = 0

while sample_count < SAMPLES:

    try:

        response = requests.get(
            PROM_URL,
            params={"query": QUERY},
            timeout=10
        )

        data = response.json()

        result = data["data"]["result"]

        # Retry instead of losing sample
        if len(result) == 0:
            print(
                f"Sample {sample_count+1}/{SAMPLES} | "
                f"No Prometheus data, retrying in 5 sec..."
            )
            time.sleep(5)
            continue

        value = round(
            float(
                result[0]["value"][1]
            ),
            2
        )

        timestamp = datetime.now()

        pd.DataFrame(
            [[timestamp, value]],
            columns=["timestamp", "rps"]
        ).to_csv(
            CSV_FILE,
            mode="a",
            header=False,
            index=False,
            float_format="%.2f"
        )

        sample_count += 1

        print(
            f"Sample {sample_count}/{SAMPLES} | "
            f"Time = {timestamp.strftime('%H:%M:%S')} | "
            f"RPS = {value:.2f}"
        )

        if sample_count < SAMPLES:
            time.sleep(20)

    except Exception as e:

        print(
            f"Sample {sample_count+1}/{SAMPLES} | "
            f"ERROR: {e}"
        )

        print("Retrying in 5 sec...")

        time.sleep(5)

print("\nData collection completed.")
print(f"Dataset saved to {CSV_FILE}")
