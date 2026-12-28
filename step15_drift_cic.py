"""
SpikeCheck step 15: DRIFT on the CIC-IDS2017 time split (idea 4, journal version; not in the IJCNN paper).

QUESTION (plain words)
  The time split trains on the earliest 60% of each category and tests on the latest 40%. Inside the test part we
  cut each category in two by time: NEAR (earlier half, closer to the training period) and FAR (later half).
  For each model we compare NEAR and FAR: false alarms on clean rows, share of attack records caught, share
  caught AND certified (delta, threshold t as in step 10). If the certificate "holds when the distribution
  changes", the FAR certified share should not fall much below the NEAR one.
LIMITS (say them in the paper)
  CIC-IDS2017 lasts one week and each day holds mostly some attack types, so NEAR/FAR also differ by day
  and by traffic mix, not only by "drift". The cut is made inside each category, which keeps the category mix
  equal in both groups, but a category that exists only on one day is still one day of traffic.
  Same thresholds for NEAR and FAR (chosen on all clean rows of half 1), so a rise in false alarms is visible.
RUN (folder results, (spk) active):  see ..\run_step15_drift_cic.bat   (smoke test: add --smoke)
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
from scipy.stats import norm


def positions(cats, rank):
    """Position in time (0 early .. 1 late) of each test row inside its own category."""
    pos = np.zeros(len(cats))
    for c in set(cats):
        idx = np.where(cats == c)[0]
        order = idx[np.argsort(rank[idx], kind="stable")]
        pos[order] = (np.arange(len(idx)) + 0.5) / len(idx)
    return pos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["snn", "mlp", "mlpb"], required=True)
    ap.add_argument("--cic-dir", required=True)
    ap.add_argument("--max-train", type=int, default=300000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gammas", type=float, nargs="+", default=[0.4])
    ap.add_argument("--sigmas", type=float, nargs="+", default=[0.5])
    ap.add_argument("--deltas", type=float, nargs="+", default=[0.10])
    ap.add_argument("--fprs", type=float, nargs="+", default=[0.05])
    ap.add_argument("--per-cat", type=int, default=100, help="attack records per category and per group")
    ap.add_argument("--n0", type=int, default=101)
    ap.add_argument("--ns", type=int, default=201)
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--alpha", type=float, default=0.001)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--T", type=int, default=20)
    ap.add_argument("--lr", type=float, default=0.002)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    # fields the shared loader reads
    a.data, a.level, a.no_ttl, a.split, a.n = "cic", "L1", False, "time", 600
    if a.n0 % 2 == 0:
        a.n0 += 1
    if a.smoke:
        a.n0, a.draws, a.ns, a.epochs, a.hidden, a.per_cat = 11, 40, 21, 2, 32, 10
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", dev)
    D = M.load_data(a, dev)
    m, mask, cidx = len(D["cols"]), D["mask"], D["cidx"]
    cats, rte = np.asarray(D["cats"]), np.asarray(D["rte"])
    pos = positions(cats, rte)
    # attack records: up to per_cat per category in each group, from the half-2 attack pool
    rng = np.random.default_rng(a.seed)
    pool, idx, grp = D["pool"], [], []
    for g, near in (("near", True), ("far", False)):
        for c in sorted(set(cats[pool])):
            ids = pool[(cats[pool] == c) & ((pos[pool] < 0.5) == near)]
            if len(ids):
                take = rng.choice(ids, min(a.per_cat, len(ids)), replace=False)
                idx += list(take); grp += [g] * len(take)
    idx, grp = np.array(idx), np.array(grp)
    cat0 = cats[idx]
    X0_np = D["enc"].transform(D["te"].iloc[idx].reset_index(drop=True))
    X0 = torch.tensor(X0_np, device=dev)
    xm = X0_np[:, cidx]
    N = len(idx)
    print("attack records: %d (near %d, far %d)" % (N, (grp == "near").sum(), (grp == "far").sum()))
    print("categories near:", dict(pd.Series(cat0[grp == "near"]).value_counts()))
    print("categories far :", dict(pd.Series(cat0[grp == "far"]).value_counts()))
    h1 = np.where(D["half1"])[0]
    pos1, y1 = pos[h1], D["y1_np"]
    bern = a.model in ("snn", "mlpb")
    tag = "step15_%s_cic_s%d_%s%s_time" % (a.model, a.seed, "g" if bern else "s",
                                          "-".join("%g" % z for z in (a.gammas if bern else a.sigmas)))
    if a.smoke:
        tag += "_smoke"
    rows = []
    for nz in (a.gammas if bern else a.sigmas):
        t0 = time.time()
        torch.manual_seed(a.seed)
        if a.model == "snn":
            model = CertSNN(D["dim"], a.hidden, a.T, nz, mask).to(dev)
            va = snn_train(model, D["Xtr"], D["ytr"], D["Xva"], D["yva"], a.epochs, a.lr, a.batch)
        elif a.model == "mlpb":
            model = BernMLP(D["dim"], a.hidden, a.T, nz, mask).to(dev)
            va = snn_train(model, D["Xtr"], D["ytr"], D["Xva"], D["yva"], a.epochs, a.lr, a.batch)
        else:
            model = M.MLP(D["dim"], a.hidden, nz, mask).to(dev)
            va = M.train(model, D["Xtr"], D["ytr"], D["Xva"], D["yva"], a.epochs, a.lr, a.batch)
        model.eval()
        for p_ in model.parameters():
            p_.requires_grad_(False)
        s1 = p_attack(model, D["X1"], a.ns) / a.ns
        neg_all = s1[y1 == 0]
        sc = p_attack(model, X0, a.n0) / a.n0
        plow = lower_bound(p_attack(model, X0, a.draws), a.draws, a.alpha)
        thr = [("natural", 0.5)]
        for f in a.fprs:
            k = int(np.floor(f * len(neg_all)))
            thr.append(("fpr%.2f" % f, float(np.sort(neg_all)[::-1][k])))
        print("\nmodel %s noise %.2f | val %.4f | [%.0f s]" % (a.model, nz, va, time.time() - t0))
        for lab, t in thr:
            caught = sc > t
            for g, near in (("near", True), ("far", False)):
                negg = (y1 == 0) & ((pos1 < 0.5) == near)
                fa_n = int((s1[negg] > t).sum()); n_neg = int(negg.sum())
                fa_ci = wilson(fa_n, n_neg)
                sel = grp == g
                n_g = int(sel.sum())
                cc = wilson(int((caught & sel).sum()), n_g)
                for d in a.deltas:
                    tau = tv_bound(xm, nz, d, a.T) if bern else np.full(N, 2 * norm.cdf(d * np.sqrt(m) / (2 * nz)) - 1)
                    cert = caught & ((plow - tau) > t)
                    ci = wilson(int((cert & sel).sum()), n_g)
                    rows.append(dict(model=a.model, seed=a.seed, noise=nz, thr=lab, t=t, group=g, delta=d,
                                     n_clean=n_neg, false_alarm=fa_n / max(n_neg, 1), fa_lo=fa_ci[0], fa_hi=fa_ci[1],
                                     n_attack=n_g, caught=float((caught & sel).sum() / n_g), caught_lo=cc[0],
                                     caught_hi=cc[1], certified=float((cert & sel).sum() / n_g), cert_lo=ci[0],
                                     cert_hi=ci[1]))
                    print("  %-8s %-4s t=%.3f | clean n=%5d false alarms %.3f | attacks n=%4d caught %.3f | cert@%.2f %.3f [%.3f,%.3f]"
                          % (lab, g, t, n_neg, fa_n / max(n_neg, 1), n_g, (caught & sel).sum() / n_g, d,
                             (cert & sel).sum() / n_g, ci[0], ci[1]), flush=True)
        pd.DataFrame(rows).to_csv(tag + "_results.csv", index=False)
    print("\nSTEP 15 DONE. Saved %s_results.csv" % tag)


if __name__ == "__main__":
    sys.exit(main())
