"""
SpikeCheck - Step 1: data checks on NSL-KDD.

WHAT THIS DOES (in plain words)
  We read the NSL-KDD files and ask the data simple questions:
  - Which features never change (always the same number)?
  - Which features are whole numbers? Which are between 0 and 1?
  - Are the "rates" really fractions of a count (for example 3 out of 10)?
  - Do some rates add up to exactly 1?
  The answers become the rules for the attacker: a changed record must still
  obey every rule, otherwise it could never exist on a real network.

HOW TO RUN
  Put KDDTrain+.txt and KDDTest+.txt in the same folder as this script, then:
  python step1_data_checks.py
  (Or give the paths: --train path/KDDTrain+.txt --test path/KDDTest+.txt)
  It prints a report and saves step1_report.json in the folder you run it from.
"""
import argparse
import json
import os
import numpy as np
import pandas as pd

COLS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "label", "difficulty",
]
CATEGORICAL = ["protocol_type", "service", "flag"]
BINARY = ["land", "logged_in", "root_shell", "su_attempted", "is_host_login",
          "is_guest_login"]
RATES = [c for c in COLS if c.endswith("_rate")]
COUNT_COLS = ["count", "srv_count", "dst_host_count", "dst_host_srv_count"]

DOS = {"back", "land", "neptune", "pod", "smurf", "teardrop", "apache2",
       "udpstorm", "processtable", "worm", "mailbomb"}
PROBE = {"satan", "ipsweep", "nmap", "portsweep", "mscan", "saint"}
R2L = {"guess_passwd", "ftp_write", "imap", "phf", "multihop", "warezmaster",
       "warezclient", "spy", "xlock", "xsnoop", "snmpguess", "snmpgetattack",
       "httptunnel", "sendmail", "named"}
U2R = {"buffer_overflow", "loadmodule", "rootkit", "perl", "sqlattack", "xterm",
       "ps"}


def find_file(name):
    """Look next to this script, then in a 'data' folder next to it."""
    here = os.path.dirname(os.path.abspath(__file__))
    for folder in (here, os.path.join(here, "data")):
        p = os.path.join(folder, name)
        if os.path.exists(p):
            return p
    return os.path.join(here, name)


def family(label):
    if label == "normal":
        return "normal"
    for name, group in (("DoS", DOS), ("Probe", PROBE), ("R2L", R2L), ("U2R", U2R)):
        if label in group:
            return name
    return "other"


def rate_fits(df, rate, denom):
    """Share of rows where the rate equals k/denom for a whole number k.
    Rates in the file are rounded to 2 decimals, so we allow 0.005 of error."""
    d = df[denom].to_numpy(dtype=float)
    r = df[rate].to_numpy(dtype=float)
    ok = d > 0
    k = np.rint(r[ok] * d[ok])
    k = np.clip(k, 0, d[ok])
    fit = np.abs(k / d[ok] - r[ok]) <= 0.005 + 1e-9
    return float(fit.mean()) if ok.any() else float("nan")


def main():
    ap = argparse.ArgumentParser()
    # Defaults: the two files in the same folder as this script, or in data/
    ap.add_argument("--train", default=find_file("KDDTrain+.txt"))
    ap.add_argument("--test", default=find_file("KDDTest+.txt"))
    ap.add_argument("--out", default="step1_report.json")
    a = ap.parse_args()
    for p in (a.train, a.test):
        if not os.path.exists(p):
            raise SystemExit(
                f"File not found: {p}\n"
                "Put KDDTrain+.txt and KDDTest+.txt in the same folder as this "
                "script (or in a folder called data), then run again.")

    tr = pd.read_csv(a.train, header=None, names=COLS)
    te = pd.read_csv(a.test, header=None, names=COLS)
    rep = {}
    rep["rows"] = {"train": len(tr), "test": len(te)}
    for name, df in (("train", tr), ("test", te)):
        df["family"] = df["label"].map(family)
    rep["families_train"] = tr["family"].value_counts().to_dict()
    rep["families_test"] = te["family"].value_counts().to_dict()
    rep["test_labels_not_in_train"] = sorted(set(te["label"]) - set(tr["label"]))

    both = pd.concat([tr, te], ignore_index=True)
    numeric = [c for c in COLS[:41] if c not in CATEGORICAL]

    rep["constant_features"] = [c for c in numeric if both[c].nunique() == 1]
    rep["missing_values"] = int(both[COLS[:41]].isna().sum().sum())
    rep["duplicates_in_train"] = int(tr[COLS[:41]].duplicated().sum())

    # Whole-number features
    rep["integer_features"] = [
        c for c in numeric if c not in RATES
        and np.allclose(both[c], np.rint(both[c]))]
    rep["non_integer_non_rate"] = [
        c for c in numeric if c not in RATES and c not in rep["integer_features"]]

    # Ranges
    rep["ranges"] = {c: [float(both[c].min()), float(both[c].max())] for c in numeric}
    rep["rates_outside_0_1"] = [c for c in RATES
                                if both[c].min() < 0 or both[c].max() > 1]
    rep["binary_not_0_1"] = [c for c in BINARY
                             if not set(both[c].unique()) <= {0, 1}]

    # Which count is each rate a fraction of? (test, do not assume)
    fits = {r: {d: round(rate_fits(both, r, d), 4) for d in COUNT_COLS}
            for r in RATES}
    rep["rate_denominator_fit"] = fits
    rep["best_denominator"] = {r: max(fits[r], key=fits[r].get) for r in RATES}

    # Rates that should add up to 1
    def sum_check(a_, b_):
        s = both[a_] + both[b_]
        return float((np.abs(s - 1) <= 0.011).mean())
    rep["sum_equals_1"] = {
        "same_srv_rate+diff_srv_rate": sum_check("same_srv_rate", "diff_srv_rate"),
        "dst_host_same_srv_rate+dst_host_diff_srv_rate": sum_check(
            "dst_host_same_srv_rate", "dst_host_diff_srv_rate"),
    }
    # Same-service rate can be undefined when count == 0
    rep["rows_with_count_zero"] = int((both["count"] == 0).sum())

    print(json.dumps(rep, indent=1))
    with open(a.out, "w") as f:
        json.dump(rep, f, indent=1)
    print("\nSaved:", a.out)


if __name__ == "__main__":
    main()
