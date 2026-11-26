import pandas as pd

PATH = "data/processed/enron_representative_sample.parquet"

df = pd.read_parquet(PATH)
df["parsed_date"] = pd.to_datetime(df["date"], errors="coerce", utc=True)

columns = ["parsed_date", "message_id", "archive_path", "sender", "subject"]

print("\nEARLIEST 15 EMAILS")
print("=" * 80)

for _, row in df.sort_values("parsed_date").head(15).iterrows():
    print("\nDate:", row["parsed_date"])
    print("Message-ID:", row["message_id"])
    print("Archive path:", row["archive_path"])
    print("Sender:", row["sender"])
    print("Subject:", row["subject"])

print("\nLATEST 15 EMAILS")
print("=" * 80)

for _, row in df.sort_values("parsed_date", ascending=False).head(15).iterrows():
    print("\nDate:", row["parsed_date"])
    print("Message-ID:", row["message_id"])
    print("Archive path:", row["archive_path"])
    print("Sender:", row["sender"])
    print("Subject:", row["subject"])
