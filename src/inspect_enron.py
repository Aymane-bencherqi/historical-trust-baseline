import tarfile

ARCHIVE = "data/raw/enron/enron_mail_20150507.tar.gz"

shown = 0

print("Opening original Enron archive...")

with tarfile.open(ARCHIVE, "r:gz") as archive:

    for member in archive:
        if not member.isfile():
            continue

        if not member.name.startswith("maildir/"):
            continue

        file_object = archive.extractfile(member)

        if file_object is None:
            continue

        raw_email = file_object.read(3000)

        print("\n" + "=" * 65)
        print("ARCHIVE PATH:", member.name)
        print("=" * 65)

        print(
            raw_email.decode(
                "latin-1",
                errors="replace"
            )
        )

        shown += 1

        if shown >= 5:
            break

print("\nInspected messages:", shown)
