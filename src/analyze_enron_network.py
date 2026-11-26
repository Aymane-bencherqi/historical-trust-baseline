import pandas as pd
from collections import Counter
from itertools import product

PATH = "data/processed/enron_representative_sample.parquet"

df = pd.read_parquet(PATH)

sender_counts = Counter()
recipient_counts = Counter()
pair_counts = Counter()
domain_counts = Counter()

for _, row in df.iterrows():
    senders = row["sender"]
    recipients = row["to"]

    senders = list(senders) if senders is not None else []
    recipients = list(recipients) if recipients is not None else []

    for sender in senders:
        sender_counts[sender] += 1

        if "@" in sender:
            domain_counts[sender.split("@")[-1]] += 1

    for recipient in recipients:
        recipient_counts[recipient] += 1

        if "@" in recipient:
            domain_counts[recipient.split("@")[-1]] += 1

    for sender, recipient in product(senders, recipients):
        pair_counts[(sender, recipient)] += 1

print("\nENRON COMMUNICATION NETWORK AUDIT")
print("=" * 60)

print("\n1. IDENTITY STATISTICS")
print("Unique senders:", len(sender_counts))
print("Unique recipients:", len(recipient_counts))
print("Senders appearing more than once:",
      sum(v > 1 for v in sender_counts.values()))
print("Recipients appearing more than once:",
      sum(v > 1 for v in recipient_counts.values()))

print("\n2. COMMUNICATION RELATIONSHIPS")
print("Unique sender-recipient pairs:", len(pair_counts))
print("Pairs appearing more than once:",
      sum(v > 1 for v in pair_counts.values()))
print("Pairs appearing at least 3 times:",
      sum(v >= 3 for v in pair_counts.values()))
print("Pairs appearing at least 5 times:",
      sum(v >= 5 for v in pair_counts.values()))

print("\n3. RECIPIENT COVERAGE")
print("Emails with at least one To recipient:",
      sum(len(x) > 0 for x in df["to"]))
print("Emails without To recipient:",
      sum(len(x) == 0 for x in df["to"]))

print("\n4. DOMAIN DISTRIBUTION")
print("Unique domains:", len(domain_counts))
print("Top 10 domains:")
for domain, count in domain_counts.most_common(10):
    print(domain, count)

print("\n5. DATE COVERAGE")
dates = pd.to_datetime(df["date"], errors="coerce", utc=True)
print("Earliest:", dates.min())
print("Latest:", dates.max())
print("Valid dates:", dates.notna().sum())

print("\n6. MESSAGE QUALITY")
print("Unique Message-IDs:", df["message_id"].nunique())
print("Duplicate Message-IDs:", df["message_id"].duplicated().sum())
print("Messages with empty bodies:",
      df["body"].fillna("").str.strip().eq("").sum())

print("\n7. RELATIONSHIP STRENGTH DISTRIBUTION")
print(pd.Series(list(pair_counts.values())).describe().round(2))

print("\nAudit completed.")
