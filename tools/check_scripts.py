"""Check the experiment scripts against their checksums.

    python tools/check_scripts.py
    python tools/check_scripts.py --original-root /path/to/the/original/project

Without an option the tool confirms that the files in experiments/ are the
released ones (SHA-256 in docs/script_checksums.csv).

The authors can also prove that the released files are the ones that ran. With
the original project path the tool undoes the path changes described in
docs/CODE_CHANGES.md in memory, compares the result with the checksum of the
original file and, where an experiment recorded the hash of its own script
before the labels were read, with results/experimentNN/protocol_freeze.json.
Nothing is written.
"""
import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = "Path(__file__).resolve().parents[1]"


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def undo(text, root):
    """The original text of a released script."""
    text = text.replace(
        "python experiments/e30_parity_detail.py   (run from the repository "
        "folder)",
        "python e30_parity_detail.py   (run from the LeukemiaCellNet folder)")
    text = re.sub(r"^python experiments/(experiment\d+\.py)", r"python \1",
                  text, flags=re.M)
    text = text.replace("<repository>", root)
    text = re.sub(r'^(\s*)' + re.escape(HERE) + r' / "([^"]+)"$',
                  lambda m: f'{m[1]}"{root}/{m[2]}"', text, flags=re.M)
    return text.replace(HERE, f'Path("{root}")')


def recorded_hash(name):
    """Hash the experiment stored: file name and content together."""
    path = ROOT / "results" / Path(name).stem / "protocol_freeze.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))["script_sha256"]


def main():
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    cli.add_argument("--original-root", metavar="PATH")
    args = cli.parse_args()
    with (ROOT / "docs" / "script_checksums.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    wrong = 0
    for row in rows:
        data = (ROOT / "experiments" / row["script"]).read_bytes()
        good = sha256(data) == row["released_sha256"]
        notes = ["released version" if good else "CHANGED after the release"]
        if args.original_root:
            original = undo(data.decode("utf-8"),
                            args.original_root.rstrip("/")).encode("utf-8")
            same = sha256(original) == row["original_sha256"]
            notes.append("original restored" if same
                         else "original NOT restored")
            good &= same
            stored = recorded_hash(row["script"])
            if stored:
                ran = sha256(row["script"].encode() + original) == stored
                notes.append("equals the hash recorded by the run" if ran
                             else "DIFFERS from the hash recorded by the run")
                good &= ran
        wrong += not good
        print(f"{row['script']:<22} {', '.join(notes)}")
    if wrong:
        raise SystemExit(f"\n{wrong} file(s) differ")


if __name__ == "__main__":
    main()
