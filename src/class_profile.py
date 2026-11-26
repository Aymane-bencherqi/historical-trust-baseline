import pandas as pd

df = pd.read_csv("data/raw/Nazario_5.csv")

df["date_parsed"] = pd.to_datetime(
    df["date"], errors="coerce", utc=True
)

df["body_length"] = df["body"].fillna("").astype(str).str.len()

df["sender_domain"] = (
    df["sender"].fillna("")
    .astype(str)
    .str.extract(r"@([^>\s]+)")[0]
    .str.lower()
)

print("\nCLASS PROFILE")
print("=" * 60)

for label, name in [(0, "LEGITIMATE"), (1, "PHISHING")]:
    subset = df[df["label"] == label]

    print(f"\n{name} - {len(subset)} emails")
    print("-" * 40)

    print("Body length:")
    print(subset["body_length"].describe().round(1).to_string())

    print("\nDate coverage:")
    print("Missing dates:", subset["date_parsed"].isna().sum())
    print("Earliest:", subset["date_parsed"].min())
    print("Latest:", subset["date_parsed"].max())

    print("\nMost common sender domains:")
    print(subset["sender_domain"].value_counts().head(10).to_string())

    url_count = (
        pd.to_numeric(subset["urls"], errors="coerce").fillna(0) > 0
    ).sum()

    print("\nEmails with URLs:", url_count)

print("\nProfile completed.")
