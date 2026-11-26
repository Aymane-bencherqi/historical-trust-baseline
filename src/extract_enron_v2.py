import tarfile
import json
from collections import Counter
from datetime import timezone
from email import policy
from email.parser import BytesParser
from email.utils import getaddresses, parsedate_to_datetime

import pyarrow as pa
import pyarrow.parquet as pq
from bs4 import BeautifulSoup

ARCHIVE = "data/raw/enron/enron_mail_20150507.tar.gz"
OUTPUT = "data/processed/enron_full_v2.parquet"
AUDIT = "reports/enron_v2_extraction_audit.json"
BATCH_SIZE = 5000

SCHEMA = pa.schema([
    ("archive_path", pa.string()), ("mailbox", pa.string()),
    ("message_id", pa.string()), ("in_reply_to", pa.string()),
    ("references", pa.string()), ("date_raw", pa.string()),
    ("date_utc", pa.string()), ("date_status", pa.string()),
    ("sender", pa.list_(pa.string())), ("to", pa.list_(pa.string())),
    ("cc", pa.list_(pa.string())), ("bcc", pa.list_(pa.string())),
    ("reply_to", pa.list_(pa.string())),
    ("x_from_raw", pa.string()), ("x_to_raw", pa.string()),
    ("x_cc_raw", pa.string()), ("x_bcc_raw", pa.string()),
    ("x_origin", pa.string()), ("x_folder", pa.string()),
    ("x_filename", pa.string()),
    ("received_headers", pa.list_(pa.string())),
    ("all_headers_json", pa.string()),
    ("subject", pa.string()), ("body", pa.string()),
])

def header_value(msg, name):
    value = msg.get(name)
    return str(value) if value is not None else None

def addresses(msg, name):
    value = msg.get(name)
    if not value:
        return []
    return [a.strip() for _, a in getaddresses([str(value)]) if a.strip()]

def extract_body(msg):
    plain, html = [], []
    for part in msg.walk():
        if part.get_content_disposition() == "attachment":
            continue
        kind = part.get_content_type()
        if kind not in ("text/plain", "text/html"):
            continue
        try:
            content = part.get_content()
            if not isinstance(content, str):
                continue
            (plain if kind == "text/plain" else html).append(content)
        except Exception:
            continue
    if plain:
        return "\\n".join(plain).strip()
    if html:
        return BeautifulSoup("\\n".join(html), "html.parser").get_text(" ", strip=True)
    return ""

def parse_date(raw):
    if not raw:
        return None, "missing"
    try:
        parsed = parsedate_to_datetime(raw)
        if parsed is None:
            return None, "unparseable"
        if parsed.tzinfo is None:
            return None, "timezone_missing"
        return parsed.astimezone(timezone.utc).isoformat(), "parsed"
    except Exception:
        return None, "unparseable"

def main():
    stats, years, message_ids, errors, rows = Counter(), Counter(), Counter(), [], []
    writer = pq.ParquetWriter(OUTPUT, SCHEMA, compression="snappy")
    try:
        with tarfile.open(ARCHIVE, "r:gz") as archive:
            for member in archive:
                if not member.isfile() or not member.name.startswith("maildir/"):
                    continue
                stats["archive_files"] += 1
                try:
                    stream = archive.extractfile(member)
                    if stream is None:
                        stats["unreadable_files"] += 1
                        continue
                    msg = BytesParser(policy=policy.default).parsebytes(stream.read())
                    raw_date = next((v for k, v in msg.raw_items() if k.lower() == "date"), None)
                    date_utc, date_status = parse_date(raw_date)
                    if date_utc:
                        years[date_utc[:4]] += 1
                    message_id = header_value(msg, "Message-ID")
                    if message_id:
                        message_ids[message_id] += 1

                    record = {
                        "archive_path": member.name,
                        "mailbox": member.name.split("/")[1],
                        "message_id": message_id,
                        "in_reply_to": header_value(msg, "In-Reply-To"),
                        "references": header_value(msg, "References"),
                        "date_raw": str(raw_date) if raw_date else None,
                        "date_utc": date_utc,
                        "date_status": date_status,
                        "sender": addresses(msg, "From"),
                        "to": addresses(msg, "To"),
                        "cc": addresses(msg, "Cc"),
                        "bcc": addresses(msg, "Bcc"),
                        "reply_to": addresses(msg, "Reply-To"),
                        "x_from_raw": header_value(msg, "X-From"),
                        "x_to_raw": header_value(msg, "X-To"),
                        "x_cc_raw": header_value(msg, "X-cc"),
                        "x_bcc_raw": header_value(msg, "X-bcc"),
                        "x_origin": header_value(msg, "X-Origin"),
                        "x_folder": header_value(msg, "X-Folder"),
                        "x_filename": header_value(msg, "X-FileName"),
                        "received_headers": [str(v) for k, v in msg.raw_items() if k.lower() == "received"],
                        "all_headers_json": json.dumps(list(msg.raw_items()), ensure_ascii=False),
                        "subject": str(msg.get("Subject") or ""),
                        "body": extract_body(msg),
                    }
                    rows.append(record)
                    stats["parsed_messages"] += 1
                    if not record["sender"]:
                        stats["missing_sender"] += 1
                    if not record["to"]:
                        stats["missing_to"] += 1
                    if not record["message_id"]:
                        stats["missing_message_id"] += 1
                    if not record["body"]:
                        stats["empty_body"] += 1
                    stats[f"date_status_{date_status}"] += 1

                    if len(rows) >= BATCH_SIZE:
                        writer.write_table(pa.Table.from_pylist(rows, schema=SCHEMA))
                        rows.clear()
                        if stats["parsed_messages"] % 25000 == 0:
                            print(f"Processed {stats['parsed_messages']:,} messages...")
                except Exception as exc:
                    stats["parse_errors"] += 1
                    if len(errors) < 30:
                        errors.append({"path": member.name, "error": str(exc)})
        if rows:
            writer.write_table(pa.Table.from_pylist(rows, schema=SCHEMA))
    finally:
        writer.close()

    stats["duplicate_message_ids"] = sum(n - 1 for n in message_ids.values() if n > 1)
    report = {
        "statistics": dict(stats),
        "year_distribution": dict(sorted(years.items())),
        "unique_message_ids": len(message_ids),
        "sample_errors": errors,
    }
    with open(AUDIT, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\\nENRON V2 EXTRACTION COMPLETED")
    print("=" * 50)
    for key, value in stats.items():
        print(f"{key}: {value:,}")
    print("\\nYEAR DISTRIBUTION")
    for year, count in sorted(years.items()):
        print(f"{year}: {count:,}")
    print("\\nUnique Message-IDs:", len(message_ids))
    print("Output:", OUTPUT)
    print("Audit:", AUDIT)

if __name__ == "__main__":
    main()
