"""
SpikeCheck - download the UNSW-NB15 files (the two official "partition" files).

IN PLAIN WORDS
  Second data set for the SpikeCheck article (the first one is NSL-KDD).
  The two files are the training part (175,341 rows) and the testing part (82,332 rows)
  that the authors of UNSW-NB15 published. They are not stored in this project; this little
  program fetches them from a public GitHub copy and puts them in the folder "data".
  It then prints their "fingerprint" (SHA-256).

  [VERIFY] The copy comes from github.com/Nir-J/ML-Projects, a third party, NOT from the
  official page of UNSW Canberra (research.unsw.edu.au/projects/unsw-nb15-dataset).
  The row counts match the official ones (175,341 and 82,332). Before the article, compare
  these two files with the ones from the official page and write the result in the doc.
  The fingerprints below are the ones of the copy checked on 15 Dec 2026.

RUN (folder D:\\spk\\spikecheck, venv active):  python download_unsw.py
"""
import hashlib
import os
import sys
import urllib.request

BASE = "https://raw.githubusercontent.com/Nir-J/ML-Projects/master/UNSW-Network_Packet_Classification/"
FILES = {
    "UNSW_NB15_training-set.csv": "bec7dd5ec88dc2a0ccc7a07879d338395ed7421750f675fd0339e07dfe0648fa",
    "UNSW_NB15_testing-set.csv": "734fe6642edf758f7c94d7d9149426b49d202fe8e7bf0bef47392489c3c0a559",
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    folder = os.path.join(here, "data")
    os.makedirs(folder, exist_ok=True)
    bad = False
    for name, expected in FILES.items():
        dest = os.path.join(folder, name)
        if not (os.path.exists(dest) and sha256(dest) == expected):
            print("Downloading", name, "...")
            urllib.request.urlretrieve(BASE + name, dest)
        ok = sha256(dest) == expected
        print(("OK       " if ok else "DIFFERENT"), name, os.path.getsize(dest), "bytes")
        bad = bad or not ok
    if bad:
        print("\nWARNING: a file is not identical to the one checked on 15 Dec 2026.")
        print("Tell your supervisor before using it.")
        return 1
    print("\nData ready in:", folder)
    return 0


if __name__ == "__main__":
    sys.exit(main())
