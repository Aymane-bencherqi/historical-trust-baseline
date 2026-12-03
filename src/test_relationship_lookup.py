import pandas as pd

path = "data/processed/enron_sender_recipient_relationships.parquet"
df = pd.read_parquet(path)

sender = "karen.cordova@enron.com"
test_recipients = [
    "tana.jones@enron.com",
    "susan.wheeler@enron.com",
    "marie.heard@enron.com",
    "test@example.com",
]

print("========== RELATIONSHIP LOOKUP ==========")

for recipient in test_recipients:
    match = df[
        (df["sender"] == sender) &
        (df["recipient"] == recipient)
    ]

    print(f"\n{sender} -> {recipient}")

    if match.empty:
        print("No outgoing relationship found.")
    else:
        row = match.iloc[0]
        print(f"Direct: {row['direct_count']}")
        print(f"Small group: {row['small_group_count']}")
        print(f"Large group: {row['large_group_count']}")
        print(f"Broadcast: {row['broadcast_count']}")
        print(f"Total: {row['total_events']}")

print("\n========== REVERSE RELATIONSHIP ==========")

reverse = df[
    (df["sender"] == "tana.jones@enron.com") &
    (df["recipient"] == sender)
]

print("Tana Jones -> Karen Cordova:")
print(reverse.to_string(index=False) if not reverse.empty else "No outgoing relationship found.")
