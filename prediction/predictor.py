import pandas as pd
from prophet import Prophet
import matplotlib.pyplot as plt

# Load metrics data
df = pd.read_csv("metrics.csv")

# Create Prophet model
model = Prophet()

# Train model
model.fit(df)

# Predict next 30 minutes
future = model.make_future_dataframe(periods=6, freq='5min')

forecast = model.predict(future)

# Show prediction results
print(forecast[['ds', 'yhat']].tail(10))

# Plot forecast
fig = model.plot(forecast)

plt.title("Predicted Workload Forecast")
plt.xlabel("Time")
plt.ylabel("Predicted Requests")

plt.show()
