import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error

# -----------------------
# Load Dataset
# -----------------------

df = pd.read_csv("workload_500_clean.csv")

series = df["rps"]

# -----------------------
# Train/Test Split
# -----------------------

train_size = int(len(series) * 0.8)

train = series[:train_size]
test = series[train_size:]

# -----------------------
# Train ARIMA
# -----------------------

model = ARIMA(
    train,
    order=(2,1,2)
)

model_fit = model.fit()

# -----------------------
# Forecast
# -----------------------

predictions = model_fit.forecast(
    steps=len(test)
)

# -----------------------
# Metrics
# -----------------------

mae = mean_absolute_error(
    test,
    predictions
)

rmse = np.sqrt(
    mean_squared_error(
        test,
        predictions
    )
)

print("\n========== ARIMA ==========")
print(f"MAE(Mean Absolute Error)  : {mae:.2f}")
print(f"RMSE(Root Mean Squared Error) : {rmse:.2f}")

# -----------------------
# Graph
# -----------------------

plt.figure(figsize=(10,5))

plt.plot(
    range(len(series)),
    series,
    label="Actual"
)

plt.plot(
    range(train_size,
          train_size + len(predictions)),
    predictions,
    label="Forecast"
)

plt.title("ARIMA Forecast (500 Samples)")
plt.xlabel("Samples")
plt.ylabel("RPS")

plt.legend()

plt.savefig(
    "arima_forecast_500.png"
)

plt.show()
