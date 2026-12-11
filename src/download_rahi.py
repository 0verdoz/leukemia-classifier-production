"""Download the Rahi 2025 ALL dataset from Zenodo and verify it.

The data itself is NOT in this repo: it is CC-BY-NC-ND 4.0, so it cannot
be redistributed. Run this script once and it fetches the record zip from
Zenodo (record 17008431), checks the md5, and unpacks it into data/rahi/.

    python src/download_rahi.py

Expected: md5 912220a13ee2255a005429d07f10f256, 1.2 GB zip holding the
balanced expression table (190 MB), balanced metadata, the complete
expression table (2.54 GB), complete metadata, and README.txt.
"""

import hashlib
import json
import os
import urllib.request
import zipfile

RECORD_ID = "17008431"
API_URL = f"https://zenodo.org/api/records/{RECORD_ID}"
EXPECTED_MD5 = "912220a13ee2255a005429d07f10f256"
DEST_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "rahi")


def md5_of(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    os.makedirs(DEST_DIR, exist_ok=True)
    print("Asking Zenodo for record", RECORD_ID)
    with urllib.request.urlopen(API_URL) as r:
        record = json.load(r)
    files = record["files"]
    zips = [f for f in files if f["key"].endswith(".zip")]
    if not zips:
        raise SystemExit("No .zip file found on the Zenodo record.")
    entry = zips[0]
    zip_path = os.path.join(DEST_DIR, entry["key"])
    print(f"Downloading {entry['key']} ({entry['size'] / 1e9:.2f} GB) ...")
    urllib.request.urlretrieve(entry["links"]["self"], zip_path)
    got = md5_of(zip_path)
    print("md5:", got)
    if got != EXPECTED_MD5:
        raise SystemExit(
            f"md5 mismatch: expected {EXPECTED_MD5}, got {got}. "
            "Delete the file and try again."
        )
    print("md5 verified. Unpacking ...")
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(DEST_DIR)
    print("Done. Files in", os.path.abspath(DEST_DIR))


if __name__ == "__main__":
    main()
