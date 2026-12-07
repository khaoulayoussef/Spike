"""
SpikeCheck - download the NSL-KDD files (KDDTrain+.txt and KDDTest+.txt).

IN PLAIN WORDS
  The data files are not stored in this project (they are big and belong to
  their authors). This little program fetches them from a public GitHub copy and
  puts them in the folder "data". It then checks their "fingerprint" (SHA-256) to
  be sure you have exactly the same files as the ones used for the results.

  [VERIFY] The copy comes from github.com/defcom17/NSL_KDD, not from the
  official site of the University of New Brunswick; compare when possible.

RUN:  python download_data.py
"""
import hashlib
import os
import sys
import urllib.request

BASE = "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/"
FILES = {
    "KDDTrain+.txt": "1b86d2f957b33082081bba410fe129b475efebcc13c9014c3f447c8271aadf95",
    "KDDTest+.txt": "fa46b0935342616aa83b7c2578db355b6a7aaabbc492248172c7a1e8b7ab8f84",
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
            url = BASE + name.replace("+", "%2B")
            print("Downloading", name, "...")
            urllib.request.urlretrieve(url, dest)
        ok = sha256(dest) == expected
        print(("OK       " if ok else "DIFFERENT"), name)
        bad = bad or not ok
    if bad:
        print("\nWARNING: a file is not identical to the one used for our results.")
        print("The numbers in the report may differ slightly. Tell your supervisor.")
        return 1
    print("\nData ready in:", folder)
    return 0


if __name__ == "__main__":
    sys.exit(main())
