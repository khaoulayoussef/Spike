"""
SpikeCheck - Step 4b: attack UCS directly (no gradient: we only ask it questions).

WHAT THIS DOES (in plain words)
  In step 4 the trickster practised on neural networks and then tried his disguises on
  UCS. UCS almost never changed its mind, but that proves nothing: he never studied UCS.
  Here he studies UCS the only way possible without a gradient: he tries many disguises
  and asks UCS about each one ("query attack"), and stops as soon as one passes as normal.
  Part 1  - which columns do the rules of UCS actually read, and can the trickster move them
            at each level?  (a rule that reads only frozen columns cannot be attacked)
  Part 2  - for 4 levels x 2 budgets, two kinds of trickster:
              blind   : may move any column the level allows
              focused : moves only the columns the rules read (he has seen the rules)
            and 1, 10, 30, 100 questions per record. After every disguise project() is applied,
            so every tested record is a legal record.

HOW TO RUN (in the 'results' folder, after steps 3b and 4):
      python ..\\step4b_ucs_direct.py
  Quick check:  python ..\\step4b_ucs_direct.py --smoke
  Saves: step4b_usage.csv, step4b_results.csv, step4b_report.json
"""
import argparse
import json
import pickle
import sys
import time

import numpy as np
import pandas as pd

from step2_project_is_valid import FEATURES, allowed_to_change, load_nslkdd, project
from step3_train_models import NUMERIC, Encoder, find_file
from step3b_train_ucs import ucs_features
from testsplit import half_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-records", type=int, default=300)
    ap.add_argument("--queries", type=int, default=100)
    ap.add_argument("--eps", type=float, nargs="+", default=[0.2, 0.4])
    ap.add_argument("--levels", nargs="+", default=["L0", "L1", "L2", "L3"])
    ap.add_argument("--model", default=None, help="default: models/ucs_seed<seed>.pkl")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        a.n_records, a.queries, a.eps, a.levels = 40, 20, [0.4], ["L0", "L2"]
    path = a.model or "models/ucs_seed%d.pkl" % a.seed
    ucs = pickle.load(open(path, "rb"))
    train_df = load_nslkdd(find_file("KDDTrain+.txt"))
    test_df = load_nslkdd(find_file("KDDTest+.txt"))
    if a.smoke:
        train_df = train_df.sample(8000, random_state=0).reset_index(drop=True)
        test_df = test_df.sample(3000, random_state=0).reset_index(drop=True)
    enc = Encoder().fit(train_df)
    half1 = half_split(test_df["label"].to_numpy())
    y = (test_df["label"] != "normal").to_numpy()
    pool = np.where((~half1) & y)[0]

    # ---------- Part 1: which columns do the rules read?
    use = np.zeros(len(FEATURES))
    for c in ucs.population.popSet:
        for k in c.specifiedAttList:
            use[k] += c.numerosity
    total = sum(c.numerosity for c in ucs.population.popSet)
    rows = []
    for k, f in enumerate(FEATURES):
        rows.append({"column": f, "rules_reading_it_%": round(100 * use[k] / total, 1),
                     "is_numeric": f in NUMERIC,
                     **{lv: (f in allowed_to_change(lv)) for lv in ["L1", "L2", "L3"]}})
    usage = pd.DataFrame(rows).sort_values("rules_reading_it_%", ascending=False)
    usage.to_csv("step4b_usage.csv", index=False)
    print("\nPART 1. Columns read by the rules (share of the %d rules that read them) and the levels that may move them" % total)
    print(usage.head(15).to_string(index=False))
    summary = {}
    for lv in ["L1", "L2", "L3"]:
        movable = usage[usage[lv] & usage.is_numeric]
        summary[lv] = float(movable["rules_reading_it_%"].gt(0).sum())
        print("  %s: %d numeric columns may move; %d of them are read by at least one rule" % (
            lv, len(movable), int((movable["rules_reading_it_%"] > 0).sum())))

    # ---------- Part 2: query attack
    rng = np.random.default_rng(a.seed)
    idx = np.sort(rng.choice(pool, min(a.n_records, len(pool)), replace=False))
    df0 = test_df.iloc[idx].reset_index(drop=True)
    pred0 = np.asarray(ucs.predict(ucs_features(df0, train_df))).astype(int)
    keep = np.where(pred0 == 1)[0]
    df0 = df0.iloc[keep].reset_index(drop=True)
    X0 = enc.transform(df0)
    n, Q = len(df0), a.queries
    print("\nPART 2. %d attack records, caught by UCS before the attack (of %d drawn)" % (n, len(idx)))
    read_cols = {f for k, f in enumerate(FEATURES) if use[k] > 0}
    out = []
    t0 = time.time()
    for level in a.levels:
        allowed = NUMERIC if level == "L0" else [c for c in allowed_to_change(level) if c in NUMERIC]
        for variant in ["blind", "focused"]:
            cols = [c for c in allowed if variant == "blind" or c in read_cols]
            if not cols:
                for eps in a.eps:
                    for q in (1, 10, 30, 100):
                        out.append({"level": level, "variant": variant, "eps": eps, "queries": q, "success": 0.0,
                                    "n_columns": 0})
                print("  %s %-7s: no column to move" % (level, variant))
                continue
            mask = np.zeros(enc.dim)
            mask[[NUMERIC.index(c) for c in cols]] = 1.0
            for eps in a.eps:
                # Q candidates per record: half random corners (+-eps), half uniform inside the box
                rep = np.repeat(np.arange(n), Q)
                noise = rng.uniform(-eps, eps, size=(n * Q, enc.dim))
                corner = eps * np.sign(rng.uniform(-1, 1, size=(n * Q, enc.dim)))
                is_corner = (np.tile(np.arange(Q), n) % 2 == 0)[:, None]
                step = np.where(is_corner, corner, noise) * mask
                Xc = np.clip(X0[rep] + step, 0, 1)
                num = enc.inverse_numeric(Xc[:, :len(NUMERIC)])
                moved = np.abs(Xc[:, :len(NUMERIC)] - X0[rep][:, :len(NUMERIC)]) > 1e-9
                base = df0.iloc[rep].reset_index(drop=True)
                adv = base.copy()
                adv[NUMERIC] = np.where(moved, num, base[NUMERIC].to_numpy(float))
                fin = adv if level == "L0" else project(adv, base, level)
                if level != "L0":
                    for c in base.columns:
                        if c not in fin.columns:
                            fin[c] = base[c].to_numpy()
                p = np.asarray(ucs.predict(ucs_features(fin, train_df))).astype(int).reshape(n, Q)
                first = np.where((p == 0).any(axis=1), (p == 0).argmax(axis=1), Q + 1)
                line = []
                for q in (1, 10, 30, 100):
                    if q > Q:
                        continue
                    sr = float((first < q).mean())
                    out.append({"level": level, "variant": variant, "eps": eps, "queries": q, "success": sr,
                                "n_columns": len(cols)})
                    line.append("%d q: %.2f" % (q, sr))
                print("  %s %-7s eps %.1f (%2d cols): %s   [%.0f s]" % (level, variant, eps, len(cols),
                                                                  "  ".join(line), time.time() - t0), flush=True)
    pd.DataFrame(out).to_csv("step4b_results.csv", index=False)
    json.dump({"settings": vars(a), "n_records": int(n), "columns_read_share": summary, "rows": out},
              open("step4b_report.json", "w"))
    print("\nSTEP 4B DONE. Saved step4b_usage.csv, step4b_results.csv, step4b_report.json")


if __name__ == "__main__":
    sys.exit(main())
