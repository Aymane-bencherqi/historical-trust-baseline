import random
import tarfile
import pandas as pd

from email import policy
from email.parser import BytesParser
from email.utils import getaddresses, parsedate_to_datetime
from pathlib import Path

ARCHIVE = "data/raw/enron/enron_mail_20150507.tar.gz"
OUTPUT = Path("data/processed/enron_representative_sample.parquet")

SAMPLE_PER_MAILBOX = 10
SEED = 42

rng = random.Random(SEED)
samples = {}
counts = {}

print("Scanning archive and sampling messages...")

with tarfile.open(ARCHIVE, "r:gz") as archive:
    for member in archive:
        if not member.isfile() or not member.name.startswith("maildir/"):
            continue

        parts = member.name.split("/")
        if len(parts) < 3:
            continue

        mailbox = parts[1]
        counts[mailbox] = counts.get(mailbox, 0) + 1

        file_object = archive.extractfile(member)
        if file_object is None:
            continue

        raw = file_object.read()

        bucket = samples.setdefault(mailbox, [])

        if len(bucket) < SAMPLE_PER_MAILBOX:
            bucket.append((member.name, raw))
        else:
            index = rng.randrange(counts[mailbox])
            if index < SAMPLE_PER_MAILBOX:
                bucket[index] = (member.name, raw)

def addresses(message, header):
    values = message.get_all(header, [])
    return [
        address.lower()
        for _, address in getaddresses([str(v) for v in values])
        if address and "@" in address
    ]

def body_text(message):
    parts = message.walk() if message.is_multipart() else [message]
    output = []

    for part in parts:
        if part.is_multipart():
            continue
        if part.get_content_type() != "text/plain":
            continue
        if part.get_content_disposition() == "attachment":
            continue

        try:
            content = part.get_content()
            if isinstance(content, str):
                output.append(content)
        except Exception:
            payload = part.get_payload(decode=True)
            if payload:
                output.append(payload.decode("utf-8", errors="replace"))

    return "\n".join(output).strip()

records = []
errors = 0

print("Parsing sampled messages...")

for mailbox, messages in samples.items():
    for archive_path, raw in messages:
        try:
            message = BytesParser(
                policy=policy.default
            ).parsebytes(raw)

            date_value = message.get("Date")

            try:
                date = parsedate_to_datetime(
                    str(date_value)
                ).isoformat() if date_value else None
            except Exception:
                date = None

            records.append({
                "archive_path": archive_path,
                "mailbox": mailbox,
                "message_id": str(message.get("Message-ID", "")).strip(),
                "date": date,
                "sender": addresses(message, "From"),
                "to": addresses(message, "To"),
                "cc": addresses(message, "Cc"),
                "bcc": addresses(message, "Bcc"),
                "subject": str(message.get("Subject", "")),
                "body": body_text(message)
            })

        except Exception:
            errors += 1

df = pd.DataFrame(records)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
df.to_parquet(OUTPUT, index=False)

print("\nREPRESENTATIVE SAMPLE AUDIT")
print("=" * 60)
print("Mailboxes found:", len(counts))
print("Sampled mailboxes:", len(samples))
print("Parsed messages:", len(df))
print("Parsing errors:", errors)
print("Missing sender:", df["sender"].apply(len).eq(0).sum())
print("Missing recipients:", df["to"].apply(len).eq(0).sum())
print("Missing subject:", df["subject"].eq("").sum())
print("Missing date:", df["date"].isna().sum())
print("Empty body:", df["body"].str.strip().eq("").sum())
print("Duplicate Message-IDs:", df["message_id"].duplicated().sum())

print("\nMESSAGES PER MAILBOX")
print(df.groupby("mailbox").size().describe().round(2))

print("\nSAVED:", OUTPUT)
