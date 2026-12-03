import pandas as pd

path = "data/processed/enron_canonical_events/enron_canonical_events.parquet"
df = pd.read_parquet(path)

matches = df[
    df["sender"].astype(str).str.contains(
        "karen.cordova@enron.com", case=False, na=False
    )
    & df["subject"].astype(str).str.contains(
        "gas contract", case=False, na=False
    )
]

print("Matching historical messages:", len(matches))

for _, row in matches.head(10).iterrows():
    print("\nSubject:", row["subject"])
    print("Sender:", row["sender"])
    print("Recipients:", row["to"])
    print("Date:", row["timestamp"])
    print("Event ID:", row["event_id"])
