"""Download the UCI Appliances Energy Prediction archive into data/.

Run from the project folder:

    python scripts/download_data.py

The archive is kept unmodified. Its SHA-256 checksum is verified so every
run of the project starts from the same bytes as the official download.
"""

import hashlib
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
ARCHIVE = DATA / "appliances_energy_prediction.zip"
URL = "https://archive.ics.uci.edu/static/public/374/appliances+energy+prediction.zip"
SHA256 = "2fccf354445d886e7917620b0195db1f3e3e34d5a067a93b844694a4c561255a"
CSV_NAME = "energydata_complete.csv"


def checksum(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download(force=False):
    DATA.mkdir(exist_ok=True)
    if ARCHIVE.exists() and not force and checksum(ARCHIVE) == SHA256:
        print(f"{ARCHIVE.name} is already present and verified.")
        return ARCHIVE

    print(f"Downloading {URL}")
    partial = ARCHIVE.with_suffix(".part")
    with urllib.request.urlopen(URL, timeout=120) as response, open(partial, "wb") as file:
        while block := response.read(1 << 20):
            file.write(block)

    found = checksum(partial)
    if found != SHA256:
        partial.unlink()
        raise ValueError(f"Checksum mismatch: expected {SHA256}, found {found}.")
    with zipfile.ZipFile(partial) as archive:
        if CSV_NAME not in archive.namelist():
            raise ValueError(f"{CSV_NAME} is missing from the archive.")
    partial.replace(ARCHIVE)
    print(f"Saved and verified {ARCHIVE.relative_to(ROOT)} ({ARCHIVE.stat().st_size:,} bytes).")
    return ARCHIVE


if __name__ == "__main__":
    download(force="--force" in sys.argv)
