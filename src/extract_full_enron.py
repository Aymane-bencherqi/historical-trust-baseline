import tarfile
import json
import time
from collections import Counter
from email import policy
from email.parser import BytesParser

import pyarrow as pa
import pyarrow.parquet as pq

ARCHIVE = "data/raw/enron/enron_mail_20150507.tar.gz"
OUTPUT = "data/processed/enron_headers_v2.parquet"
AUDIT = "reports/enron_headers_v2_audit.json"
BATCH_SIZE = 5000

SCHEMA = pa.schema([
    ("archive_path", pa.string()),
    ("message_id", pa.string()),
    ("in_reply_to", pa.string()),
    ("references", pa.string()),
    ("reply_to_raw", pa.string()),
    ("x_from_raw", pa.string()),
    ("x_to_raw", pa.string()),
    ("x_cc_raw", pa.string()),
    ("x_bcc_raw", pa.string()),
    ("x_origin", pa.string()),
    ("x_folder", pa.string()),
    ("x_filename", pa.string()),
    ("received_headers", pa.list_(pa.string())),
    ("all_headers_json", pa.string()),
])

def get_header(msg, name):
    value = msg.get(name)
    return str(value) if value is not None else None

def main():
    start = time.time()
    stats = Counter()
    rows = []
    errors = []

    writer = pq.ParquetWriter(
        OUTPUT, SCHEMA, compression="snappy"
    )

    try:
        with tarfile.open(ARCHIVE, "r:gz") as archive:
            for member in archive:
                if not member.isfile() or not member.name.startswith("maildir/"):
                    continue

                stats["archive_files_seen"] += 1

                try:
                    stream = archive.extractfile(member)
                    if stream is None:
                        stats["unreadable"] += 1
                        continue

                    # Parse headers only; do not process the message body.
                    msg = BytesParser(policy=policy.default).parse(
                        stream, headersonly=True
                    )

                    rows.append({
                        "archive_path": member.name,
                        "message_id": get_header(msg, "Message-ID"),
                        "in_reply_to": get_header(msg, "In-Reply-To"),
                        "references": get_header(msg, "References"),
                        "reply_to_raw": get_header(msg, "Reply-To"),
                        "x_from_raw": get_header(msg, "X-From"),
                        "x_to_raw": get_header(msg, "X-To"),
                        "x_cc_raw": get_header(msg, "X-cc"),
                        "x_bcc_raw": get_header(msg, "X-bcc"),
                        "x_origin": get_header(msg, "X-Origin"),
                        "x_folder": get_header(msg, "X-Folder"),
                        "x_filename": get_header(msg, "X-FileName"),
                        "received_headers": [
                            str(v) for k, v in msg.raw_items()
                            if k.lower() == "received"
                        ],
                        "all_headers_json": json.dumps(
                            list(msg.raw_items()), ensure_ascii=False
                        ),
                    })

                    stats["headers_parsed"] += 1

                    if len(rows) >= BATCH_SIZE:
                        writer.write_table(
                            pa.Table.from_pylist(rows, schema=SCHEMA)
                        )
                        rows.clear()

                    if stats["archive_files_seen"] % 5000 == 0:
                        elapsed = (time.time() - start) / 60
                        print(
                            f"Scanned {stats['archive_files_seen']:,} | "
                            f"Parsed {stats['headers_parsed']:,} | "
                            f"Errors {stats['errors']:,} | "
                            f"Elapsed {elapsed:.1f} min",
                            flush=True
                        )

                except Exception as exc:
                    stats["errors"] += 1
                    if len(errors) < 30:
                        errors.append({
                            "path": member.name,
                            "error": repr(exc)
                        })

        if rows:
            writer.write_table(
                pa.Table.from_pylist(rows, schema=SCHEMA)
            )

    finally:
        writer.close()

    report = {
        "statistics": dict(stats),
        "elapsed_seconds": round(time.time() - start, 2),
        "sample_errors": errors,
        "output": OUTPUT
    }

    with open(AUDIT, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\nHEADER EXTRACTION COMPLETE")
    print(json.dumps(report, indent=2), flush=True)

if __name__ == "__main__":
    main()
