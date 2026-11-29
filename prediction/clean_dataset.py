import pandas as pd

df = pd.read_csv("workload_500_clean.csv")

df = df[df["rps"] > 5]

df.to_csv(
    "workload_500_clean.csv",
    index=False
)

print(len(df))
