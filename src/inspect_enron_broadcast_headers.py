import tarfile
from email import policy
from email.parser import BytesParser

ARCHIVE = "data/raw/enron/enron_mail_20150507.tar.gz"

TARGETS = [
    "maildir/blair-l/deleted_items/35.",
    "maildir/ring-r/inbox/38.",
    "maildir/cuilla-m/inbox/22.",
]

with tarfile.open(ARCHIVE, "r:gz") as archive:
    for path in TARGETS:
        member = archive.getmember(path)
        raw = archive.extractfile(member).read()
        msg = BytesParser(policy=policy.default).parsebytes(raw)

        print("\n" + "=" * 80)
        print("FILE:", path)

        for name, value in msg.raw_items():
            print(f"{name}: {value}")

