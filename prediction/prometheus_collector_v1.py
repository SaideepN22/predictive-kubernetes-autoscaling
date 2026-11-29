import requests
import pandas as pd
from datetime import datetime

PROM_URL = "http://localhost:9090/api/v1/query"
QUERY = "sum(flask_http_request_total)"

response = requests.get(
    PROM_URL,
    params={"query": QUERY}
)

data = response.json()

value = float(
    data["data"]["result"][0]["value"][1]
)

timestamp = datetime.now()

df = pd.DataFrame(
    [[timestamp, value]],
    columns=["timestamp", "requests"]
)

try:
    existing = pd.read_csv("workload.csv")
    df = pd.concat([existing, df], ignore_index=True)
except:
    pass

df.to_csv(
    "workload.csv",
    index=False
)

print(df.tail())
