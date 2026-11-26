import tarfile
from email import policy
from email.parser import BytesParser
from email.utils import getaddresses, parsedate_to_datetime
from pathlib import Path
import pandas as pd

ARCHIVE = "data/raw/enron/enron_mail_20150507.tar.gz"
OUTPUT = Path("data/processed/enron_sample_1000.parquet")
LIMIT = 1000


def get_addresses(message, header):
    values = message.get_all(header, [])
    return [
        address.lower()
        for _, address in getaddresses([str(v) for v in values])
        if address and "@" in address
    ]


def extract_body(message):
    parts = message.walk() if message.is_multipart() else [message]

    texts = []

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
                texts.append(content)
        except Exception:
            payload = part.get_payload(decode=True)
            if payload:
                charset = part.get_content_charset() or "utf-8"
                texts.append(payload.decode(charset, errors="replace"))

    return "\n".join(texts).strip()


def parse_date(message):
    value = message.get("Date")

    if not value:
        return None

    try:
        return parsedate_to_datetime(str(value)).isoformat()
    except Exception:
        return None


records = []
errors = 0

print("Reading first", LIMIT, "emails from original archive...")

with tarfile.open(ARCHIVE, "r:gz") as archive:

    for member in archive:
        if not member.isfile() or not member.name.startswith("maildir/"):
            continue

        file_object = archive.extractfile(member)

        if file_object is None:
            continue

        try:
            raw = file_object.read()
            message = BytesParser(policy=policy.default).parsebytes(raw)

            parts = member.name.split("/")

            records.append({
                "archive_path": member.name,
                "mailbox": parts[1] if len(parts) > 1 else None,
                "message_id": str(message.get("Message-ID", "")).strip(),
                "date": parse_date(message),
                "sender": get_addresses(message, "From"),
                "to": get_addresses(message, "To"),
                "cc": get_addresses(message, "Cc"),
                "bcc": get_addresses(message, "Bcc"),
                "subject": str(message.get("Subject", "")),
                "body": extract_body(message),
                "x_origin": str(message.get("X-Origin", "")),
                "x_folder": str(message.get("X-Folder", ""))
            })

        except Exception:
            errors += 1

        if len(records) >= LIMIT:
            break

df = pd.DataFrame(records)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
df.to_parquet(OUTPUT, index=False)

print("\nPARSER TEST RESULTS")
print("=" * 55)
print("Parsed messages:", len(df))
print("Parsing errors:", errors)
print("Missing Message-ID:", df["message_id"].eq("").sum())
print("Missing sender:", df["sender"].apply(len).eq(0).sum())
print("Missing recipients:", (df["to"].apply(len) == 0).sum())
print("Missing subject:", df["subject"].eq("").sum())
print("Missing date:", df["date"].isna().sum())
print("Empty body:", df["body"].str.strip().eq("").sum())
print("Unique mailboxes:", df["mailbox"].nunique())
print("Duplicate Message-IDs:", df["message_id"].duplicated().sum())

print("\nBODY LENGTH")
print(df["body"].str.len().describe().round(2).to_string())

print("\nDATE EXAMPLES")
print(df["date"].dropna().head(5).to_string(index=False))

print("\nSENDER EXAMPLES")
print(df["sender"].head(5).to_string(index=False))

print("\nSaved to:", OUTPUT)
