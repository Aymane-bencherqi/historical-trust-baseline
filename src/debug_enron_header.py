import os
from email.parser import BytesHeaderParser
from email import policy

root = os.path.abspath("data/raw/enron/maildir")
extended_root = "\\\\?\\" + root
relative = "blair-l/deleted_items/35."
path = os.path.join(extended_root, *relative.split("/"))

print("Path:", repr(path))
print("Exists:", os.path.exists(path))

try:
    with open(path, "rb") as f:
        header = bytearray()
        while True:
            line = f.readline()
            if not line or line in (b"\n", b"\r\n", b"\r"):
                break
            header.extend(line)

    msg = BytesHeaderParser(policy=policy.default).parsebytes(bytes(header))
    print("PARSED SUCCESSFULLY")
    print("Message-ID:", msg.get("Message-ID"))
    print("X-From:", msg.get("X-From"))

except Exception as e:
    print("ERROR:", repr(e))
