"""
SpikeCheck step 17 (idea 2, journal version; NOT in the IJCNN paper): a TIGHTER certificate for Bernoulli rate coding.

QUESTION (plain words)
  The certificate of the paper says: "if the clean record is called attack with probability at least p_low, then every
  disguise in the box is still called attack with probability at least p_low - TV", where TV is a distance between the
  spike patterns. This uses only the distance, so it is not the best that can be proved. The Neyman-Pearson (NP) bound
  uses the whole likelihood ratio and is the BEST possible bound that holds for every classifier (see np_cert.py).
  Here we certify the same trained models with both bounds, on the same records and draws, and compare:
    cert_tv : certified when  p_low - TV > t      (the paper's rule)
    cert_np : certified when  NP bound > t        (new; rigorous, conservative by rounding down on a lattice)
  Nothing about the networks changes, so any difference comes from the certificate only.
  Checks printed: records certified by TV but not by NP (must be 0; both are valid bounds and NP is tighter).
WHICH MODELS: snn and mlpb (both use Bernoulli noise gamma on the movable columns). Data: UNSW-NB15 level L1, no TTL.
HOW TO RUN (folder results, (spk) active): ..\run_step17_np.bat   (smoke test: add smoke)
Saves step17_<model>_unsw_L1_s<seed>_results.csv
"""
import argparse
import sys
import time

import numpy as np
import pandas as pd
import torch

import step7a_mlp_gaussian as M
from step3_train_models import train as snn_train
from step9_bernoulli_mlp import BernMLP
from step4k_spikecert import CertSNN, lower_bound, p_attack, tv_bound
from step8a_rigor import wilson
import np_cert as C


def np_bounds(xm, plow, gamma, T, delta, h):
    """NP lower bound of the probability of 'attack' under the worst disguise, one value per record (0 if plow <= 0.5)"""
    out = np.zeros(len(xm))
    for i in range(len(xm)):
        if plow[i] > 0.5:
            out[i] = C.np_value_join(xm[i], gamma, delta, T, float(plow[i]), h)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["snn", "mlpb"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gamma", type=float, default=0.4)
    ap.add_argument("--deltas", type=float, nargs="+", default=[0.05, 0.10, 0.20, 0.30, 0.40])
    ap.add_argument("--fprs", type=float, nargs="+", default=[0.05])
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--n0", type=int, default=101)
    ap.add_argument("--ns", type=int, default=201)
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--alpha", type=float, default=0.001)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--T", type=int, default=20)
    ap.add_argument("--lr", type=float, default=0.002)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--h", type=float, default=1e-3, help="lattice step of the NP computation (smaller = tighter, slower)")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    a.data, a.level, a.no_ttl = "unsw", "L1", True
    if a.smoke:
        a.n, a.draws, a.ns, a.epochs, a.hidden = 40, 40, 21, 2, 32
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    D = M.load_data(a, dev)
    mask, cidx = D["mask"], D["cidx"]
    xm = D["X0_np"][:, cidx]
    y1 = D["y1_np"]
    t0 = time.time()
    torch.manual_seed(a.seed)
    if a.model == "snn":
        model = CertSNN(D["dim"], a.hidden, a.T, a.gamma, mask).to(dev)
    else:
        model = BernMLP(D["dim"], a.hidden, a.T, a.gamma, mask).to(dev)
    va = snn_train(model, D["Xtr"], D["ytr"], D["Xva"], D["yva"], a.epochs, a.lr, a.batch)
    model.eval()
    for p_ in model.parameters():
        p_.requires_grad_(False)
    s1 = p_attack(model, D["X1"], a.ns) / a.ns
    neg_all = s1[y1 == 0]
    k = p_attack(model, D["X0"], a.draws)
    plow = lower_bound(k, a.draws, a.alpha)
    sc = p_attack(model, D["X0"], a.n0) / a.n0
    thr = [("natural", 0.5)]
    for f in a.fprs:
        thr.append(("fpr%.2f" % f, float(np.sort(neg_all)[::-1][int(np.floor(f * len(neg_all)))])))
    print("model %s seed %d | val %.4f | %d attack records | thresholds %s | [%.0f s]"
          % (a.model, a.seed, va, len(xm), ", ".join("%s=%.3f" % x for x in thr), time.time() - t0), flush=True)
    rows = []
    for d in a.deltas:
        tau = tv_bound(xm, a.gamma, d, a.T)
        npb = np_bounds(xm, plow, a.gamma, a.T, d, a.h)
        tvb = plow - tau
        for lab, t in thr:
            caught = sc > t
            c_tv = caught & (tvb > t)
            c_np = caught & (npb > t)
            bad = int((c_tv & ~c_np).sum())
            ci_tv, ci_np = wilson(int(c_tv.sum()), len(xm)), wilson(int(c_np.sum()), len(xm))
            rows.append(dict(model=a.model, seed=a.seed, gamma=a.gamma, thr=lab, t=t, delta=d, n=len(xm),
                             caught=float(caught.mean()), cert_tv=float(c_tv.mean()), tv_lo=ci_tv[0], tv_hi=ci_tv[1],
                             cert_np=float(c_np.mean()), np_lo=ci_np[0], np_hi=ci_np[1], tv_not_np=bad,
                             mean_tvb=float(tvb[caught].mean()) if caught.any() else np.nan,
                             mean_npb=float(npb[caught].mean()) if caught.any() else np.nan))
            print("  delta %.2f %-8s t=%.3f | caught %.3f | certified: TV %.3f -> NP %.3f | TV-not-NP %d (must be 0) | [%.0f s]"
                  % (d, lab, t, caught.mean(), c_tv.mean(), c_np.mean(), bad, time.time() - t0), flush=True)
        pd.DataFrame(rows).to_csv("step17_%s_unsw_L1_s%d%s_results.csv" % (a.model, a.seed, "_smoke" if a.smoke else ""), index=False)
    print("\nSTEP 17 DONE. Saved step17_%s_unsw_L1_s%d%s_results.csv" % (a.model, a.seed, "_smoke" if a.smoke else ""))


if __name__ == "__main__":
    sys.exit(main())
