"""
SpikeCheck - Step 2: the "guard" for attacked records: project() and is_valid().

WHAT THIS DOES (in plain words)
  An attack program will change numbers in a record to fool the detector.
  But a changed record must still be a record that could exist on a real
  network. This file contains two tools:

  is_valid(x, x_orig, level)  -> True/False for each record.
      Asks: "does this record obey every rule?"
  project(x_adv, x_orig, level) -> a repaired copy of each record.
      Fixes a changed record: puts back what the attacker is not allowed to
      touch, rounds whole numbers, keeps rates equal to "k out of count", etc.
      After project(), is_valid() must say True.

  The rules come from Step 1 (checked on the data) and from the four levels of
  section 15 of the proposal:
    L0  no rule at all (the usual "unconstrained" baseline)
    L1  strict: only the fields of the attacker's own flow
        (duration, src_bytes, dst_bytes, wrong_fragment, urgent);
        the duration may only become longer (a delay), never shorter
    L2  L1 + traffic over the last 2 seconds (count, srv_count and their rates)
    L3  L2 + the history of the last 100 connections (dst_host_* features);
        the "upper bound" on what an attacker could do
  Never changeable at L1-L3: protocol_type, service, flag, land and the 13
  "inside the machine" features (hot ... is_guest_login), num_outbound_cmds.

  [VERIFY] The choice of which feature belongs to which level is our draft
  mapping of section 15 onto the NSL-KDD columns, not yet checked by a source.

HOW TO RUN (self-test on the real data)
  Put KDDTrain+.txt and KDDTest+.txt next to this script, then:
      python step2_project_is_valid.py
  It checks that real records pass, attacks random changes, repairs them with
  project(), and saves step2_report.json.

HOW TO USE IN LATER STEPS
      from step2_project_is_valid import project, is_valid, load_nslkdd
      x_orig = load_nslkdd("KDDTest+.txt")[FEATURES]
      x_fixed = project(x_attacked, x_orig, level="L2")
      ok = is_valid(x_fixed, x_orig, level="L2")
"""
import json
import os
import sys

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
FEATURES = COLS[:41]          # the 41 measurements; label and difficulty are NOT inputs
CATEGORICAL = ["protocol_type", "service", "flag"]

# Which rate is "k out of which count" (found in Step 1, 100% fit)
DENOMINATOR = {
    "serror_rate": "count", "rerror_rate": "count",
    "same_srv_rate": "count", "diff_srv_rate": "count",
    "srv_serror_rate": "srv_count", "srv_rerror_rate": "srv_count",
    "srv_diff_host_rate": "srv_count",
    "dst_host_same_srv_rate": "dst_host_count",
    "dst_host_diff_srv_rate": "dst_host_count",
    "dst_host_same_src_port_rate": "dst_host_count",
    "dst_host_serror_rate": "dst_host_count",
    "dst_host_rerror_rate": "dst_host_count",
    "dst_host_srv_diff_host_rate": "dst_host_srv_count",
    "dst_host_srv_serror_rate": "dst_host_srv_count",
    "dst_host_srv_rerror_rate": "dst_host_srv_count",
}
RATES = list(DENOMINATOR)
RATE_TOL = 0.005 + 1e-9   # the files give rates with 2 decimals

# Whole-number features with their allowed maximum (largest value seen in
# KDDTrain+ / KDDTest+, or the limit of the feature: 511 for the 2-second
# window, 255 for the host window, 0/1 for binary ones).
INT_MAX = {
    "duration": 57715, "src_bytes": 1379963888, "dst_bytes": 1309937401,
    "land": 1, "wrong_fragment": 3, "urgent": 3, "hot": 101,
    "num_failed_logins": 5, "logged_in": 1, "num_compromised": 7479,
    "root_shell": 1, "su_attempted": 2, "num_root": 7468,
    "num_file_creations": 100, "num_shells": 5, "num_access_files": 9,
    "num_outbound_cmds": 0, "is_host_login": 1, "is_guest_login": 1,
    "count": 511, "srv_count": 511, "dst_host_count": 255,
    "dst_host_srv_count": 255,
}

# What the attacker may change directly, by level (draft mapping, [VERIFY])
L1_FIELDS = ["duration", "src_bytes", "dst_bytes", "wrong_fragment", "urgent"]
L2_FIELDS = L1_FIELDS + ["count", "srv_count", "serror_rate", "srv_serror_rate",
                         "rerror_rate", "srv_rerror_rate", "same_srv_rate",
                         "diff_srv_rate", "srv_diff_host_rate"]
L3_FIELDS = L2_FIELDS + ["dst_host_count", "dst_host_srv_count"] + [
    r for r in RATES if r.startswith("dst_host_")]
MUTABLE = {"L1": L1_FIELDS, "L2": L2_FIELDS, "L3": L3_FIELDS}
LENGTHEN_ONLY = {"L1", "L2"}   # duration can only be delayed in L1 and L2


def _level(level):
    if level not in ("L0", "L1", "L2", "L3"):
        raise ValueError("level must be 'L0', 'L1', 'L2' or 'L3'")
    return level


def allowed_to_change(level):
    """Features that may differ from the original record at this level:
    the ones the attacker changes, plus the rates whose count may change
    (a rate is 'k out of count', so when the count moves the rate moves)."""
    level = _level(level)
    if level == "L0":
        return list(FEATURES)
    base = set(MUTABLE[level])
    derived = {r for r, d in DENOMINATOR.items() if d in base}
    return [c for c in FEATURES if c in base or c in derived]


def load_nslkdd(path):
    """Read a KDDTrain+/KDDTest+ file into a table with the 43 column names."""
    return pd.read_csv(path, header=None, names=COLS)


def _num(df, cols):
    return df[cols].to_numpy(dtype=float)


def _snap_rate(r, d):
    """Closest legal rate for a wished rate r when the count is d: a rate must be
    'k out of d' (k whole, 0 <= k <= d), written with 2 decimals. If the wished
    rate (rounded to 2 decimals) is already legal, keep it; else use the closest k."""
    r = np.clip(np.nan_to_num(r), 0, 1)
    d = np.asarray(d, dtype=float)
    pos = d > 0
    dd = np.where(pos, d, 1.0)
    r2 = np.round(r, 2)
    k2 = np.rint(r2 * dd)
    legal = (k2 >= 0) & (k2 <= dd) & (np.abs(r2 - k2 / dd) <= RATE_TOL)
    k = np.clip(np.rint(r * dd), 0, dd)
    out = np.where(legal, r2, np.round(k / dd, 2))
    return np.where(pos, out, 0.0)


def check(x, x_orig=None, level="L2"):
    """Rule by rule: a table of True/False, one row per record, one column per
    rule. True = the record obeys the rule. Use it to see WHY a record fails."""
    level = _level(level)
    x = x.reset_index(drop=True)
    res = pd.DataFrame(index=x.index)
    if level == "L0":
        res["no_rule_at_L0"] = True
        return res
    o = None if x_orig is None else x_orig.reset_index(drop=True)

    res["no_missing_value"] = ~x[FEATURES].isna().any(axis=1)
    xf = x[FEATURES]

    # whole numbers inside their allowed range
    ok_int = np.ones(len(x), dtype=bool)
    for c, mx in INT_MAX.items():
        v = pd.to_numeric(xf[c], errors="coerce").to_numpy(dtype=float)
        ok_int &= (v >= 0) & (v <= mx) & (np.abs(v - np.rint(v)) < 1e-9)
    res["whole_numbers_in_range"] = ok_int

    # rates: between 0 and 1 and equal to k / its own count
    ok_rate = np.ones(len(x), dtype=bool)
    for r, dcol in DENOMINATOR.items():
        rate = pd.to_numeric(xf[r], errors="coerce").to_numpy(dtype=float)
        d = pd.to_numeric(xf[dcol], errors="coerce").to_numpy(dtype=float)
        k = np.rint(rate * d)
        good = (rate >= 0) & (rate <= 1) & (k >= 0) & (k <= d)
        good &= np.abs(rate - np.where(d > 0, k / np.where(d > 0, d, 1), 0)) <= RATE_TOL
        good &= np.where(d > 0, True, rate == 0)   # no connection -> rate 0
        ok_rate &= good
    res["rates_are_k_out_of_count"] = ok_rate

    # protocol links seen in the data: urgent only on tcp; wrong_fragment never
    # on tcp; land only on tcp
    proto = xf["protocol_type"]
    res["protocol_links"] = (
        ((xf["urgent"] == 0) | (proto == "tcp"))
        & ((xf["wrong_fragment"] == 0) | (proto != "tcp"))
        & ((xf["land"] == 0) | (proto == "tcp")))

    if o is not None:
        allowed = set(allowed_to_change(level))
        frozen = [c for c in FEATURES if c not in allowed]
        same = np.ones(len(x), dtype=bool)
        for c in frozen:
            if c in CATEGORICAL:
                same &= (xf[c].to_numpy() == o[c].to_numpy())
            else:
                same &= np.isclose(pd.to_numeric(xf[c], errors="coerce").to_numpy(dtype=float),
                                   o[c].to_numpy(dtype=float), atol=1e-9)
        res["frozen_features_unchanged"] = same
        if level in LENGTHEN_ONLY:
            res["duration_only_longer"] = (xf["duration"].to_numpy(dtype=float)
                                           >= o["duration"].to_numpy(dtype=float))
    return res


def is_valid(x, x_orig=None, level="L2"):
    """True/False for each record: does it obey every rule of this level?"""
    return check(x, x_orig, level).all(axis=1).to_numpy()


def project(x_adv, x_orig, level="L2"):
    """Repair attacked records so that they obey every rule of the level.
    Takes the attacker's numbers only for the features it may change, then
    rounds, clips and moves every rate to the nearest legal "k out of count".
    Returns a new table."""
    level = _level(level)
    xa = x_adv.reset_index(drop=True)[FEATURES].copy()
    xo = x_orig.reset_index(drop=True)[FEATURES].copy()
    if level == "L0":
        return xa
    allowed = allowed_to_change(level)
    out = xo.copy()

    # 1) take the attacker's value only where it is allowed to change things
    for c in allowed:
        out[c] = xa[c].to_numpy()

    # 2) whole numbers: round, then clip to the allowed range
    for c, mx in INT_MAX.items():
        if c in allowed:
            v = pd.to_numeric(out[c], errors="coerce").to_numpy(dtype=float)
            v = np.where(np.isnan(v), xo[c].to_numpy(dtype=float), v)
            out[c] = np.clip(np.rint(v), 0, mx)

    # 3) duration: only longer at L1/L2
    if level in LENGTHEN_ONLY:
        out["duration"] = np.maximum(out["duration"].to_numpy(dtype=float),
                                     xo["duration"].to_numpy(dtype=float))

    # 4) protocol links (cannot send urgent data outside tcp, etc.)
    proto = xo["protocol_type"]
    out.loc[proto != "tcp", "urgent"] = 0
    out.loc[proto == "tcp", "wrong_fragment"] = 0

    # 5) rates = k out of their own count.
    #    The attacker's wished rate is moved to the nearest legal "k out of
    #    count" for the (possibly new) count. A rate nobody touched stays as
    #    close as possible to its old value when its count changed.
    for r, dcol in DENOMINATOR.items():
        if r not in allowed:
            continue
        d_new = out[dcol].to_numpy(dtype=float)
        rate_adv = pd.to_numeric(xa[r], errors="coerce").to_numpy(dtype=float)
        rate_adv = np.where(np.isnan(rate_adv), xo[r].to_numpy(dtype=float), rate_adv)
        out[r] = _snap_rate(rate_adv, d_new)

    return out[FEATURES]


# ---------------------------------------------------------------- self-test
def _find(name):
    here = os.path.dirname(os.path.abspath(__file__))
    for folder in (here, os.path.join(here, "data")):
        p = os.path.join(folder, name)
        if os.path.exists(p):
            return p
    raise SystemExit("File not found: %s. Put it next to this script." % name)


def _random_attack(x, rng, strength=0.3):
    """A crude, unrealistic 'attack': random noise on every number. It is only
    meant to show that project() can repair any mess."""
    xa = x.copy()
    for c in FEATURES:
        if c in CATEGORICAL:
            continue
        v = x[c].to_numpy(dtype=float)
        xa[c] = v * rng.lognormal(0, strength, len(x)) + rng.normal(0, strength, len(x))
    return xa


def main():
    train = load_nslkdd(_find("KDDTrain+.txt"))
    test = load_nslkdd(_find("KDDTest+.txt"))
    rng = np.random.default_rng(0)
    report = {"real_records_valid": {}, "random_attack": {}}

    print("TEST 1 - do the REAL records obey our rules? (they must: 100%)")
    for name, df in (("train", train), ("test", test)):
        for lv in ("L1", "L2", "L3"):
            res = check(df[FEATURES], df[FEATURES], lv)
            share = float(res.all(axis=1).mean())
            report["real_records_valid"][f"{name}_{lv}"] = share
            print(f"  {name} {lv}: {100 * share:.3f}% valid")
            if share < 1:
                print("    rules failing:", (~res).sum()[(~res).sum() > 0].to_dict())

    print("\nTEST 2 - random noise on attack records, before and after project()")
    atk = test[test["label"] != "normal"]
    atk = atk.sample(min(10000, len(atk)), random_state=0)
    xo = atk[FEATURES].reset_index(drop=True)
    xa = _random_attack(xo, rng)
    for lv in ("L1", "L2", "L3"):
        before = float(is_valid(xa, xo, lv).mean())
        xp = project(xa, xo, lv)
        after = float(is_valid(xp, xo, lv).mean())
        twice = project(xp, xo, lv)
        same = bool(np.allclose(twice[[c for c in FEATURES if c not in CATEGORICAL]].to_numpy(dtype=float),
                                xp[[c for c in FEATURES if c not in CATEGORICAL]].to_numpy(dtype=float)))
        frozen_ok = bool(check(xp, xo, lv)["frozen_features_unchanged"].all())
        n_changed = int(sum((xp[c].to_numpy(dtype=float) != xo[c].to_numpy(dtype=float)).any()
                            for c in FEATURES if c not in CATEGORICAL))
        report["random_attack"][lv] = {
            "valid_before_project": before, "valid_after_project": after,
            "project_twice_gives_same": same, "frozen_unchanged": frozen_ok,
            "features_that_changed": n_changed,
            "features_allowed_to_change": len(allowed_to_change(lv))}
        print(f"  {lv}: valid before = {100 * before:.1f}%  after project() = "
              f"{100 * after:.1f}%  | twice-the-same={same}  frozen-unchanged={frozen_ok}  "
              f"features changed = {n_changed} (allowed {len(allowed_to_change(lv))})")

    with open("step2_report.json", "w") as f:
        json.dump(report, f, indent=2)
    print("\nSaved step2_report.json")


if __name__ == "__main__":
    sys.exit(main())
