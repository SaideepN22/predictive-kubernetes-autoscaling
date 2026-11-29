import pandas as pd
from prophet import Prophet
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt
import numpy as np

# -----------------------
# Load Dataset
# -----------------------

df = pd.read_csv("workload_90.csv")

df = df.rename(
    columns={
        "timestamp": "ds",
        "rps": "y"
    }
)

df["ds"] = pd.to_datetime(df["ds"])

# -----------------------
# Train/Test Split
# -----------------------

train_size = int(len(df) * 0.8)

train = df[:train_size]
test = df[train_size:]

# -----------------------
# Train Prophet
# -----------------------

model = Prophet()

model.fit(train)

# -----------------------
# Predict
# -----------------------

future = model.make_future_dataframe(
    periods=len(test),
    freq="20s"
)

forecast = model.predict(future)

predictions = forecast["yhat"].tail(
    len(test)
).values

actual = test["y"].values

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

print("\n========== PROPHET ==========")
print(f"MAE(Mean Absolute Error) : {mae:.2f}")
print(f"RMSE(Root Mean Squared Error) : {rmse:.2f}")

# -----------------------
# Forecast Graph
# -----------------------

fig = model.plot(
    forecast
)

plt.title(
    "Prophet Forecast"
)

plt.xlabel(
    "Time"
)

plt.ylabel(
    "RPS"
)

plt.savefig(
    "prophet_forecast.png"
)

plt.show()
