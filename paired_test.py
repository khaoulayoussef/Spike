"""
SpikeCheck - paired test (reviewer point: 'no paired test').
Reads the *_records.csv files written by step10_fpr_category.py --records, for the same data/level/seeds,
and compares two models record by record (same attack records, same seed).
Statistic: difference in the certified share of all attack records at one delta and one threshold,
with a paired bootstrap 95% interval (records resampled, 10000 times) per seed and for the 3 seeds pooled,
plus the exact sign test (records certified by A only vs by B only, McNemar-style).
Usage (from D:\\spk\\spikecheck\\results):  python ..\\paired_test.py unsw L1 nottl
"""
import glob, sys
import numpy as np, pandas as pd
from scipy.stats import binomtest

data, level = sys.argv[1], sys.argv[2]
nottl = "_nottl" if (len(sys.argv) > 3 and sys.argv[3] == "nottl") else ""
col = sys.argv[4] if len(sys.argv) > 4 else "cert_natural_0.10"
suffix = sys.argv[5] if len(sys.argv) > 5 else ""
seeds = [int(z) for z in sys.argv[6].split(",")] if len(sys.argv) > 6 else [0, 1, 2]
models = {"snn": "g0.4", "mlpb": "g0.4", "mlp": "s0.5"}
rng = np.random.default_rng(0)

def load(model, seed):
    f = glob.glob("step10_%s_%s_%s_s%d%s_%s%s_records.csv" % (model, data, level, seed, nottl, models[model], suffix))
    if len(f) != 1:
        raise SystemExit("Missing or ambiguous file for %s seed %d: %s" % (model, seed, f))
    return pd.read_csv(f[0])

def boot(d, B=10000):
    idx = rng.integers(0, len(d), (B, len(d)))
    m = d[idx].mean(1)
    return np.percentile(m, [2.5, 97.5])

pairs = [("snn", "mlpb"), ("snn", "mlp"), ("mlpb", "mlp")]
for a, b in pairs:
    allA, allB = [], []
    print("\n%s  minus  %s   (certified share of attack records, column %s)" % (a, b, col))
    for s in seeds:
        A, B = load(a, s), load(b, s)
        if len(A) != len(B) or not (A["category"].values == B["category"].values).all():
            print("  seed %d: the two files do not hold the same records, pairing impossible" % s)
            continue
        x, y = A[col].values.astype(float), B[col].values.astype(float)
        d = x - y
        lo, hi = boot(d)
        only_a, only_b = int(((x == 1) & (y == 0)).sum()), int(((x == 0) & (y == 1)).sum())
        p = binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
        print("  seed %d: %+.3f  [95%% %+.3f, %+.3f]  only %s: %d, only %s: %d, sign test p=%.4f"
              % (s, d.mean(), lo, hi, a, only_a, b, only_b, p))
        allA.append(x); allB.append(y)
    if allA:
        d = np.concatenate(allA) - np.concatenate(allB)
        lo, hi = boot(d)
        print("  3 seeds pooled: %+.3f  [95%% %+.3f, %+.3f]  (records of different seeds overlap, so this interval is optimistic)" % (d.mean(), lo, hi))
