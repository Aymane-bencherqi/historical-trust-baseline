import pandas as pd

path = "data/processed/enron_canonical_events/enron_canonical_events.parquet"
df = pd.read_parquet(path)

print("Total canonical events:", len(df))
print("\nColumns:")
print(df.columns.tolist())

print("\nData types:")
print(df[["sender", "to", "timestamp", "event_id"]].dtypes)

print("\nSample sender and recipient values:")

for _, row in df[["sender", "to", "timestamp"]].head(5).iterrows():
    print("\nSender:", repr(row["sender"]))
    print("Sender type:", type(row["sender"]).__name__)
    print("Recipients:", repr(row["to"]))
    print("Recipients type:", type(row["to"]).__name__)
    print("Timestamp:", row["timestamp"])
