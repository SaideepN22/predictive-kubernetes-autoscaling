import pandas as pd
import subprocess
from prophet import Prophet

# Load workload data
df = pd.read_csv("../prediction/metrics.csv")

# Train model
model = Prophet()
model.fit(df)

# Predict next workload
future = model.make_future_dataframe(periods=1, freq='5min')
forecast = model.predict(future)

predicted_load = forecast['yhat'].iloc[-1]

print(f"Predicted workload: {predicted_load:.2f}")

threshold = 200

if predicted_load > threshold:
    print("High workload predicted")
    print("Scaling deployment from 2 → 4 replicas")

    subprocess.run([
        "kubectl",
        "scale",
        "deployment",
        "student-app-deployment",
        "--replicas=4"
    ])

else:
    print("Normal workload")
