"""
SpikeCheck step 11: what if the attacker can move the MOST IMPORTANT columns? (reviewer point M4, "movable sets
containing only high-importance columns")

WHY (in plain words)
  In the paper the 14 movable columns (level L1: dur, spkts, dpkts, sbytes, ...) are OUR assumption.
  A reviewer asks: what if the attacker could move exactly the columns the detector relies on most? Then the
  guarantee should be harder to obtain. Here we do not change the detector or the certificate. We only change
  WHICH 14 columns are movable (same number, so the comparison is fair):
    --pick importance : the 14 numeric columns with the highest importance in a random forest trained on the
                        training rows (importance = how much the forest uses the column; a ranking, not a proof)
    --pick random     : 14 numeric columns drawn at random (a control: is "important" worse than "any 14"?)
  The same step 10 code then trains the model (snn, mlpb or mlp) and computes the certified share, the
  false-alarm target and the per-category table. Files get the suffix _imp14 or _rnd14.

HOW TO RUN (folder D:\\spk\\spikecheck\\results, (spk) active), one line at a time:
  python ..\\step11_important_columns.py --model snn  --pick importance --seed 0 --gammas 0.4 --deltas .10 --fprs .10
  python ..\\step11_important_columns.py --model mlpb --pick importance --seed 0 --gammas 0.4 --deltas .10 --fprs .10
  python ..\\step11_important_columns.py --model mlp  --pick importance --seed 0 --sigmas 0.5 --deltas .10 --fprs .10
  (every other option of step10 works too; --data unsw and --no-ttl are added for you)
  Quick test: add --smoke.     Prints and saves the list of columns: step11_columns_<pick>_s<seed>.txt
"""
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier

import step5a_unsw_spikecert as U
import step7a_mlp_gaussian as M
import step10_fpr_category as S10


def pop_option(name, default, cast):
    if name in sys.argv:
        i = sys.argv.index(name)
        v = cast(sys.argv[i + 1])
        del sys.argv[i:i + 2]
        return v
    return default


pick = pop_option("--pick", "importance", str)
k = pop_option("--top-k", 14, int)
if pick not in ("importance", "random"):
    raise SystemExit("--pick must be importance or random")
for flag in ("--no-ttl",):
    if flag not in sys.argv:
        sys.argv.append(flag)
if "--data" not in sys.argv:
    sys.argv += ["--data", "unsw"]
if sys.argv[sys.argv.index("--data") + 1] != "unsw":
    raise SystemExit("step 11 is written for UNSW-NB15 only (--data unsw)")
seed = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 0
sys.argv += ["--suffix", "_%s%d" % ("imp" if pick == "importance" else "rnd", k)]

_orig = M.load_data


def patched(a, dev):
    D = _orig(a, dev)
    tr = U.load_unsw("UNSW_NB15_training-set.csv")
    numeric = [c for c in tr.columns if c not in U.CATEGORICAL + U.NOT_INPUT]
    if a.no_ttl:
        numeric = [c for c in numeric if c not in U.TTL_COLS]
    nn = len(numeric)
    Xtr = D["Xtr"].detach().cpu().numpy()[:, :nn]         # numeric columns come first in the encoding (as cidx assumes)
    ytr = D["ytr"].detach().cpu().numpy()
    rng = np.random.default_rng(seed)
    if pick == "importance":
        sel = rng.choice(len(Xtr), min(60000, len(Xtr)), replace=False)
        rf = RandomForestClassifier(n_estimators=100, max_depth=12, n_jobs=-1, random_state=seed)
        rf.fit(Xtr[sel], ytr[sel])
        order = np.argsort(-rf.feature_importances_)
        chosen = [int(i) for i in order[:k]]
        ranking = ["%s (%.3f)" % (numeric[i], rf.feature_importances_[i]) for i in order[:min(25, nn)]]
    else:
        chosen = sorted(int(i) for i in rng.choice(nn, k, replace=False))
        ranking = []
    cols = [numeric[i] for i in chosen]
    old = set(D["cols"])
    mask = torch.zeros(D["dim"], device=dev)
    mask[chosen] = 1.0
    D["mask"], D["cidx"], D["cols"] = mask, chosen, cols
    msg = ["pick = %s, %d columns (L1 had %d, overlap with L1: %d)" % (pick, k, len(old), len(old & set(cols))),
           "movable: " + ", ".join(cols)]
    if ranking:
        msg.append("forest importance ranking (top 25): " + "; ".join(ranking))
    print("\n".join(msg))
    open("step11_columns_%s_s%d.txt" % (pick, seed), "w", encoding="utf-8").write("\n".join(msg) + "\n")
    return D


M.load_data = patched
if __name__ == "__main__":
    sys.exit(S10.main())
