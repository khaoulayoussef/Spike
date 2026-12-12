"""
SpikeCheck - Step 4e: a smarter attack on UCS (the rules vote; the trickster listens to the vote).

WHAT THIS DOES (in plain words)
  In step 4b the trickster tried disguises blindly and only learned "caught / not caught".
  Here he also learns HOW SURE the rules are: UCS gives a probability that the record is an
  attack (the vote of the rules that match it). He keeps a disguise only if that probability
  goes down, and starts the next disguise from the best one so far (a guided random search).
  No gradient is used. After every disguise project() is applied, so every tested record
  is a legal record. We count a record as fooled when the vote for 'normal' beats 'attack'.
  At the end the best disguise of each record is asked once more with the usual predict().

HOW TO RUN (folder results, after steps 3b and 4b):
      python ..\\step4e_ucs_guided.py
  Quick check:  python ..\\step4e_ucs_guided.py --smoke
  Saves: step4e_results.csv, step4e_report.json
"""
import argparse
import json
import pickle
import sys
import time

import numpy as np
import pandas as pd

from step2_project_is_valid import allowed_to_change, load_nslkdd, project
from step3_train_models import NUMERIC, Encoder, find_file
from step3b_train_ucs import ucs_features
from testsplit import half_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-records", type=int, default=300)
    ap.add_argument("--rounds", type=int, default=300)
    ap.add_argument("--eps", type=float, nargs="+", default=[0.2, 0.4])
    ap.add_argument("--levels", nargs="+", default=["L1", "L2", "L3"])
    ap.add_argument("--frac", type=float, default=0.3, help="share of allowed columns changed per round")
    ap.add_argument("--model", default=None)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        a.n_records, a.rounds, a.eps, a.levels = 40, 12, [0.4], ["L2"]
    ucs = pickle.load(open(a.model or "models/ucs_seed%d.pkl" % a.seed, "rb"))
    train_df = load_nslkdd(find_file("KDDTrain+.txt"))
    test_df = load_nslkdd(find_file("KDDTest+.txt"))
    if a.smoke:
        train_df = train_df.sample(8000, random_state=0).reset_index(drop=True)
        test_df = test_df.sample(3000, random_state=0).reset_index(drop=True)
    enc = Encoder().fit(train_df)
    half1 = half_split(test_df["label"].to_numpy())
    y = (test_df["label"] != "normal").to_numpy()
    pool = np.where((~half1) & y)[0]
    rng = np.random.default_rng(a.seed)
    idx = np.sort(rng.choice(pool, min(a.n_records, len(pool)), replace=False))
    df0 = test_df.iloc[idx].reset_index(drop=True)
    pred0 = np.asarray(ucs.predict(ucs_features(df0, train_df))).astype(int)
    df0 = df0.iloc[np.where(pred0 == 1)[0]].reset_index(drop=True)
    X0 = enc.transform(df0)
    n = len(df0)
    print("%d attack records caught by UCS before the attack (of %d drawn)" % (n, len(idx)))

    def p_attack(df):
        p = np.asarray(ucs.predict_proba(ucs_features(df, train_df)))
        return p[:, 1], p[:, 0]

    def disguise(Xc, rows, level):
        num = enc.inverse_numeric(Xc[:, :len(NUMERIC)])
        moved = np.abs(Xc[:, :len(NUMERIC)] - X0[rows][:, :len(NUMERIC)]) > 1e-9
        base = df0.iloc[rows].reset_index(drop=True)
        adv = base.copy()
        adv[NUMERIC] = np.where(moved, num, base[NUMERIC].to_numpy(float))
        fin = project(adv, base, level)
        for c in base.columns:
            if c not in fin.columns:
                fin[c] = base[c].to_numpy()
        return fin

    marks = [m for m in (1, 10, 30, 100, 300, 1000) if m <= a.rounds]
    out = []
    t0 = time.time()
    for level in a.levels:
        cols = [c for c in allowed_to_change(level) if c in NUMERIC]
        mask = np.zeros(enc.dim)
        mask[[NUMERIC.index(c) for c in cols]] = 1.0
        for eps in a.eps:
            cur = X0.copy()
            s_best, s_norm = p_attack(df0)            # round 0: the record as it is
            first = np.full(n, a.rounds + 1)           # round at which it was first fooled
            lo = np.clip(X0 - eps, 0, 1)
            hi = np.clip(X0 + eps, 0, 1)
            final_df = df0.copy()
            for r in range(1, a.rounds + 1):
                act = np.where(first > a.rounds)[0]
                if len(act) == 0:
                    break
                pick = (rng.random((len(act), enc.dim)) < a.frac) & (mask > 0)
                sign = np.where(rng.random((len(act), enc.dim)) < 0.5, -1.0, 1.0)
                cand = np.where(pick, X0[act] + sign * eps, cur[act])
                cand = np.minimum(np.maximum(cand, lo[act]), hi[act])
                fin = disguise(cand, act, level)
                pa, pn = p_attack(fin)
                better = pa < s_best[act]
                cur[act[better]] = cand[better]
                s_best[act[better]] = pa[better]
                fooled = pn > pa
                newly = act[fooled]
                first[newly] = r
                for j, k in enumerate(act):
                    if fooled[j]:
                        final_df.iloc[k] = fin.iloc[j][final_df.columns].to_numpy()
            line = []
            for q in marks:
                sr = float((first <= q).mean())
                out.append({"level": level, "eps": eps, "queries": q, "success": sr, "n_columns": len(cols), "n": int(n)})
                line.append("%d q: %.2f" % (q, sr))
            # control: the fooled disguises asked again with the usual predict()
            ok = first <= a.rounds
            if ok.any():
                chk = np.asarray(ucs.predict(ucs_features(final_df[ok], train_df))).astype(int)
                agree = float((chk == 0).mean())
            else:
                agree = float("nan")
            out.append({"level": level, "eps": eps, "queries": -1, "success": agree, "n_columns": len(cols), "n": int(n)})
            print("  %s eps %.1f (%2d cols): %s | usual predict() agrees on %.2f of the fooled   [%.0f s]" % (
                level, eps, len(cols), "  ".join(line), agree, time.time() - t0), flush=True)
            pd.DataFrame(out).to_csv("step4e_results.csv", index=False)
    json.dump({"settings": vars(a), "n_records": int(n), "rows": out}, open("step4e_report.json", "w"))
    print("\n(queries = -1 row: share of the fooled disguises that the usual predict() also calls normal)")
    print("STEP 4E DONE. Saved step4e_results.csv, step4e_report.json")


if __name__ == "__main__":
    sys.exit(main())
