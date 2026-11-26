import tarfile
from email import policy
from email.parser import BytesParser

ARCHIVE = "data/raw/enron/enron_mail_20150507.tar.gz"

TARGETS = [
    "maildir/kaminski-v/discussion_threads/436.",
    "maildir/haedicke-m/all_documents/910.",
    "maildir/zufferli-j/inbox/quotes/33.",
]

with tarfile.open(ARCHIVE, "r:gz") as tar:
    members = {m.name: m for m in tar.getmembers()}

    for path in TARGETS:
        print("\n" + "=" * 80)
        print("ARCHIVE PATH:", path)

        member = members.get(path)
        if member is None:
            print("NOT FOUND")
            continue

        raw = tar.extractfile(member).read()
        msg = BytesParser(policy=policy.default).parsebytes(raw)

        for header in ["Date", "From", "To", "Subject", "Message-ID"]:
            print(f"{header}: {msg.get(header)}")

        print("\nRAW DATE HEADER:")
        print(msg.raw_items().__iter__().__next__() if False else
              next((v for k, v in msg.raw_items() if k.lower() == "date"), "MISSING"))
