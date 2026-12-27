"""
SpikeCheck step 10: (1) certified detection rate at a FIXED false-alarm rate, (2) results PER ATTACK CATEGORY,
(3) the same on the corrected CIC-IDS2017 (--data cic).  Answers reviewer points M4 and M7.

WHY (in plain words)
  A detector that says "attack" for everything is certified 100% but useless. So the certified share must be
  read at a stated false-alarm rate. Here we choose the threshold on the CLEAN half 1 so that the false-alarm
  rate is exactly (at most) 5%, 10%, 20% ... and then we count the attack records that are CAUGHT and CERTIFIED
  at that threshold. The natural threshold 0.5 (majority vote) is also reported.
  Certificate with threshold t (same proof as Proposition 1): the smoothed classifier answers "attack" when
  P[attack] > t. If p_low - tau > t then P'[attack] >= p_low - tau > t for EVERY disguise in the box, so the
  answer stays "attack". (t = 0.5 is the paper's rule.) Note p_low is at most 0.993 with 1000 draws, so a high
  threshold t leaves little room for tau: a certified box at a low false-alarm rate may be very small. That is
  the honest result, not a bug.
  The same rule (total variation) is used for the SNN, the Bernoulli MLP and the Gaussian MLP, so the
  comparison is fair.  Per category: the 600 attack records are split by their attack type (UNSW: attack_cat;
  CIC: the label text) and caught / certified shares are given with Wilson intervals. Use --per-cat 60 to take
  up to 60 records of EACH category instead of 600 at random (small categories are then not empty).

HOW TO RUN (folder results, (spk) active), one line at a time:
  python ..\\step10_fpr_category.py --model snn  --data unsw --level L1 --no-ttl --seed 0 --gammas 0.4 --per-cat 60
  python ..\\step10_fpr_category.py --model mlpb --data unsw --level L1 --no-ttl --seed 0 --gammas 0.4 --per-cat 60
  python ..\\step10_fpr_category.py --model mlp  --data unsw --level L1 --no-ttl --seed 0 --sigmas 0.5 --per-cat 60
  CIC-IDS: add  --data cic --cic-dir D:\\spk\\cicids2017   (see cic_loader.py first)
  Quick test: add --smoke.   Saves step10_..._results.csv
"""
import argparse
import sys
import time

import numpy as np
import pandas as pd
import torch
from scipy.stats import norm

import step7a_mlp_gaussian as M
from step3_train_models import train as snn_train
from step9_bernoulli_mlp import BernMLP
from step4k_spikecert import CertSNN, lower_bound, p_attack, tv_bound
from step8a_rigor import wilson


def categories(D, a):
    if "cats" in D:
        return np.asarray(D["cats"])
    te = D["te"]
    return te["attack_cat"].to_numpy() if a.data == "unsw" else te["label"].to_numpy()


def pick_records(D, a, dev):
    """X0 = attack records of half 2. per-cat 0: random as before; per-cat k: up to k per category."""
    cats = categories(D, a)
    if a.per_cat <= 0:
        idx = D["idx"]
    else:
        rng = np.random.default_rng(a.seed)
        pool = D["pool"]
        parts = []
        for c in sorted(set(cats[pool])):
            ids = pool[cats[pool] == c]
            parts.append(rng.choice(ids, min(a.per_cat, len(ids)), replace=False))
        idx = np.sort(np.concatenate(parts))
    X0_np = D["enc"].transform(D["te"].iloc[idx].reset_index(drop=True))
    return torch.tensor(X0_np, device=dev), X0_np, cats[idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["snn", "mlp", "mlpb"], required=True)
    ap.add_argument("--data", choices=["nsl", "unsw", "cic"], default="unsw")
    ap.add_argument("--cic-dir", default="")
    ap.add_argument("--max-train", type=int, default=300000)
    ap.add_argument("--level", default="L1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gammas", type=float, nargs="+", default=[0.4])
    ap.add_argument("--sigmas", type=float, nargs="+", default=[0.5])
    ap.add_argument("--deltas", type=float, nargs="+", default=[0.03, 0.05, 0.10])
    ap.add_argument("--fprs", type=float, nargs="+", default=[0.05, 0.10, 0.20])
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--per-cat", type=int, default=0)
    ap.add_argument("--n0", type=int, default=101)
    ap.add_argument("--ns", type=int, default=201, help="draws per clean row for the score")
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--alpha", type=float, default=0.001)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--T", type=int, default=20)
    ap.add_argument("--lr", type=float, default=0.002)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--no-ttl", action="store_true")
    ap.add_argument("--split", choices=["random", "time"], default="random", help="CIC only: random stratified or time-based split")
    ap.add_argument("--records", action="store_true", help="also save one 0/1 row per attack record (for the paired test)")
    ap.add_argument("--suffix", default="", help="text added at the end of the output file names (used by step 11)")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.n0 % 2 == 0:
        a.n0 += 1
    if a.smoke:
        a.n, a.n0, a.draws, a.ns, a.epochs, a.hidden = 60, 11, 40, 21, 2, 32
        a.gammas, a.sigmas = [0.4], [0.5]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", dev)
    D = M.load_data(a, dev)
    m, mask, cidx = len(D["cols"]), D["mask"], D["cidx"]
    X0, X0_np, cat0 = pick_records(D, a, dev)
    xm = X0_np[:, cidx]
    N = len(X0_np)
    print("attack records: %d, categories: %s" % (N, dict(pd.Series(cat0).value_counts())))
    bern = a.model in ("snn", "mlpb")
    rows = []
    tag = "step10_%s_%s_%s_s%d%s_%s%s" % (a.model, a.data, a.level, a.seed, "_nottl" if a.no_ttl else "",
                                         "g" if bern else "s", "-".join("%g" % z for z in (a.gammas if bern else a.sigmas)))
    if a.per_cat:
        tag += "_pc%d" % a.per_cat
    if a.split == "time":
        tag += "_time"
    tag += a.suffix
    y1 = D["y1_np"]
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
        s1 = p_attack(model, D["X1"], a.ns) / a.ns                     # clean score = share of 'attack' passes
        neg, pos = s1[y1 == 0], s1[y1 == 1]
        sc = p_attack(model, X0, a.n0) / a.n0                          # draws that CHOOSE the class
        plow = lower_bound(p_attack(model, X0, a.draws), a.draws, a.alpha)   # fresh draws for the bound
        thr = [("natural", 0.5)]
        for f in a.fprs:
            k = int(np.floor(f * len(neg)))
            thr.append(("fpr%.2f" % f, float(np.sort(neg)[::-1][k])))
        print("\n%s %.2f | val %.4f | clean half 1: %d normal, %d attack rows | [%.0f s]"
              % ("gamma" if bern else "sigma", nz, va, len(neg), len(pos), time.time() - t0))
        rec = pd.DataFrame({"category": cat0})
        for lab, t in thr:
            fa, tpr = float((neg > t).mean()), float((pos > t).mean())
            caught = sc > t
            line = "  %-9s t=%.3f | false alarms %.3f | detection (half 1) %.3f | caught (attack records) %.3f |" % (
                lab, t, fa, tpr, caught.mean())
            base = dict(model=a.model, data=a.data, level=a.level, seed=a.seed, noise=nz, thr=lab, t=t,
                        fpr_actual=fa, tpr_half1=tpr)
            for d in a.deltas:
                if bern:
                    tau = tv_bound(xm, nz, d, a.T)
                else:
                    tau = np.full(N, 2 * norm.cdf(d * np.sqrt(m) / (2 * nz)) - 1)
                cert = caught & ((plow - tau) > t)
                rec["caught_%s" % lab] = caught.astype(int)
                rec["cert_%s_%.2f" % (lab, d)] = cert.astype(int)
                line += " cert@%.2f %.3f |" % (d, cert.mean())
                for c in ["ALL"] + sorted(set(cat0)):
                    sel = np.ones(N, bool) if c == "ALL" else (cat0 == c)
                    n_c = int(sel.sum())
                    ci = wilson(int((cert & sel).sum()), n_c)
                    cc = wilson(int((caught & sel).sum()), n_c)
                    rows.append(dict(base, delta=d, category=c, n=n_c, caught=float((caught & sel).sum() / n_c),
                                     caught_lo=cc[0], caught_hi=cc[1], certified=float((cert & sel).sum() / n_c),
                                     cert_lo=ci[0], cert_hi=ci[1]))
            if t >= 0.995:
                line += " NOTE: %.1f%% of normal rows get ALL passes 'attack', so this false-alarm target cannot be reached by votes" % (100 * (neg >= 1.0).mean())
            print(line, flush=True)
        df = pd.DataFrame(rows)
        # per-category table at the natural threshold and at the first false-alarm target
        for lab in [thr[0][0], thr[1][0] if len(thr) > 1 else thr[0][0]]:
            dd = df[(df.noise == nz) & (df.thr == lab) & (df.delta == a.deltas[-1])]
            print("  per category at threshold '%s', delta %.2f:  category | n | caught | certified" % (lab, a.deltas[-1]))
            for _, r in dd.iterrows():
                print("     %-18s %4d  %.2f  %.2f" % (r.category, r.n, r.caught, r.certified))
        df.to_csv(tag + "_results.csv", index=False)
        if a.records:
            rec.to_csv(tag + "_records.csv", index=False)
    print("\nSTEP 10 DONE. Saved %s_results.csv" % tag)


if __name__ == "__main__":
    sys.exit(main())
