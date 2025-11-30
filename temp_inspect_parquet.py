import pandas as pd

file_path = "data/processed/XAUUSD/1d_features.parquet"
df = pd.read_parquet(file_path)
print(df.columns)