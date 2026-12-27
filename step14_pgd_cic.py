"""
SpikeCheck step 14: the step 8a protocol (strong attack PGD+EOT inside the box, certified AND fooled must be 0)
run on CIC-IDS2017 (--data cic, optionally --split time). Copy of step8a_rigor.py with three extra options.

WHAT IS FIXED (compared with steps 5a and 7a)
  1. ONE classifier everywhere. The "smoothed classifier" is: take --n0 single random passes (default 101,
     odd, so no ties), answer with the majority. Clean accuracy, detection and false alarms are measured
     with THIS classifier (before: mean of 11 softmax, a different classifier).
  2. SEPARATE draws (Cohen 2019). The first --n0 draws CHOOSE the class of an attack record ("caught" =
     majority says attack). A second, fresh set of --draws draws gives the one-sided lower bound p_low of
     the chance of the chosen class. (Before: the same 1000 draws did both jobs.)
  3. Confidence intervals: Wilson 95% interval for every share (certified of ALL attack records, caught,
     fooled, and clean rates). Seeds are then combined by summarize_step8.py.
  4. We always print and save the certified share of ALL attack records (a caught record that is not
     certified counts as not certified; a missed record counts as not certified).
  Models: --model snn (noise floor gamma, --gammas) or --model mlp (Gaussian sigma, --sigmas).
  Data:   --data unsw (use --no-ttl) or --data nsl. Same split, same movable columns as before.
  Equal effort: you can also change --hidden and --T for the SNN, and --epochs for both.

HOW TO RUN (folder D:\\spk\\spikecheck\\results, (spk) active), one line at a time, see run_step8a.bat.
  Quick test:  python ..\\step8a_rigor.py --model snn --data unsw --level L1 --no-ttl --smoke
"""
import argparse
import json
import sys
import time

import numpy as np
import pandas as pd
import torch
from scipy.stats import norm

import step7a_mlp_gaussian as M
from step3_train_models import SpikeFn, train as snn_train
from step9_bernoulli_mlp import BernMLP
from step4k_spikecert import CertSNN, attack as snn_attack, lower_bound, p_attack, tv_bound


def wilson(k, n, z=1.96):
    """95% Wilson interval for a share k/n"""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (float(max(c - h, 0.0)), float(min(c + h, 1.0)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["snn", "mlp", "mlpb"], required=True)
    ap.add_argument("--data", choices=["nsl", "unsw", "cic"], default="unsw")
    ap.add_argument("--cic-dir", default="")
    ap.add_argument("--max-train", type=int, default=300000)
    ap.add_argument("--split", choices=["random", "time"], default="random")
    ap.add_argument("--level", default="L1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gammas", type=float, nargs="+", default=[0.4])
    ap.add_argument("--sigmas", type=float, nargs="+", default=[0.3, 0.5])
    ap.add_argument("--deltas", type=float, nargs="+", default=[0.01, 0.03, 0.05, 0.1])
    ap.add_argument("--n", type=int, default=600, help="attack records")
    ap.add_argument("--n0", type=int, default=101, help="draws that CHOOSE the class (odd)")
    ap.add_argument("--draws", type=int, default=1000, help="fresh draws for the lower bound p_low")
    ap.add_argument("--check-draws", type=int, default=500)
    ap.add_argument("--alpha", type=float, default=0.001)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--eot", type=int, default=4)
    ap.add_argument("--restarts", type=int, default=2)
    ap.add_argument("--slopes", type=float, nargs="+", default=[25.0, 5.0])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--T", type=int, default=20)
    ap.add_argument("--lr", type=float, default=0.002)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--n-clean", type=int, default=0,
                    help="use only this many rows of half 1 for the clean metrics (0 = all, slower)")
    ap.add_argument("--no-ttl", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.n0 % 2 == 0:
        a.n0 += 1
    if a.smoke:
        a.n, a.n0, a.draws, a.check_draws, a.steps, a.eot, a.restarts = 60, 11, 40, 20, 3, 2, 2
        a.gammas, a.sigmas, a.deltas, a.slopes, a.epochs, a.hidden = [0.4], [0.3], [0.02, 0.05], [25.0], 2, 32
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", dev)
    D = M.load_data(a, dev)
    m, mask, seed = len(D["cols"]), D["mask"], a.seed
    xm = D["X0_np"][:, D["cidx"]]
    X1, y1 = D["X1"], D["y1_np"]
    if a.n_clean and a.n_clean < len(y1):
        sel = np.sort(np.random.default_rng(1).choice(len(y1), a.n_clean, replace=False))
        X1, y1 = X1[torch.tensor(sel, device=dev)], y1[sel]
    bern = a.model in ("snn", "mlpb")          # Bernoulli-spike noise (floor gamma); mlp = Gaussian sigma
    noises = a.gammas if bern else a.sigmas
    name = "gamma" if bern else "sigma"
    tag = "step14_%s_%s_%s_s%d%s_%s%s%s%s" % (
        a.model, a.data, a.level, seed, "_nottl" if a.no_ttl else "", name,
        "-".join("%g" % z for z in noises),
        "_h%d" % a.hidden if a.hidden != 128 else "", "_T%d" % a.T if a.T != 20 else "")
    tag += ("_lr%g" % a.lr if a.lr != 0.002 else "") + ("_ep%d" % a.epochs if a.epochs != 30 else "") + ("_d%d" % a.draws if a.draws != 1000 else "") + ("_time" if a.split == "time" else "")
    rows, report, t0 = [], {"settings": vars(a), "movable": D["cols"], "runs": {}}, time.time()

    def add(nz, d, what, v, lo=None, hi=None):
        rows.append(dict(model=a.model, data=a.data, level=a.level, seed=seed, noise=nz, delta=d,
                         what=what, value=v, ci_lo=lo, ci_hi=hi))

    for nz in noises:
        torch.manual_seed(seed)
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
        # 1. clean metrics with the SAME classifier that is certified (majority of n0 single passes)
        k1 = p_attack(model, X1, a.n0)
        pred = (k1 > a.n0 / 2).astype(int)
        acc, det, fa = float((pred == y1).mean()), float(pred[y1 == 1].mean()), float(pred[y1 == 0].mean())
        n1, n0c = int((y1 == 1).sum()), int((y1 == 0).sum())
        ci_acc, ci_det, ci_fa = wilson(acc * len(y1), len(y1)), wilson(det * n1, n1), wilson(fa * n0c, n0c)
        print("\n%s %.2f | val %.4f | CERTIFIED-classifier metrics on half 1 (%d rows): accuracy %.4f [%.4f, %.4f]"
              " | detection %.3f | false alarms %.3f [%.3f, %.3f] | [%.0f s]"
              % (name, nz, va, len(y1), acc, ci_acc[0], ci_acc[1], det, fa, ci_fa[0], ci_fa[1], time.time() - t0),
              flush=True)
        add(nz, 0.0, "acc_half1", acc, *ci_acc)
        add(nz, 0.0, "detection_half1", det, *ci_det)
        add(nz, 0.0, "false_alarm_half1", fa, *ci_fa)
        # 2. attack records: CHOOSE the class with n0 draws, BOUND with fresh draws
        kc = p_attack(model, D["X0"], a.n0)
        caught = kc > a.n0 / 2
        kb = p_attack(model, D["X0"], a.draws)
        plow = lower_bound(kb, a.draws, a.alpha)
        N = len(caught)
        cl = wilson(int(caught.sum()), N)
        print("   attack records caught (chosen with %d draws): %.3f [%.3f, %.3f]" % (a.n0, caught.mean(), cl[0], cl[1]))
        add(nz, 0.0, "caught_share_all", float(caught.mean()), *cl)
        cert, cert2 = {}, {}
        for d in a.deltas:
            if bern:
                c = caught & ((plow - tv_bound(xm, nz, d, a.T)) > 0.5)
            else:
                plc = np.clip(plow, 0.0, 1 - 1e-12)
                l2 = d * np.sqrt(m)
                c = caught & (plc > 0.5) & (nz * norm.ppf(plc) >= l2)          # Cohen
                tv = 2 * norm.cdf(l2 / (2 * nz)) - 1
                c2 = caught & ((plow - tv) > 0.5)                                # same rule as the SNN
                cert2[d] = c2
                ci2 = wilson(int(c2.sum()), N)
                add(nz, d, "certified_share_all_tvrule", float(c2.mean()), *ci2)
            cert[d] = c
            ci = wilson(int(c.sum()), N)
            print("   delta %.2f | certified: %.3f of ALL attack records [%.3f, %.3f] | %.3f of caught ones"
                  % (d, c.mean(), ci[0], ci[1], c[caught].mean() if caught.any() else 0), flush=True)
            add(nz, d, "certified_share_all", float(c.mean()), *ci)
        # 3. strong attack (PGD + EOT, inside the box)
        for d in a.deltas:
            fooled = np.zeros(N, bool)
            if bern:
                gens = [Xa for sl in a.slopes for Xa in snn_attack(model, D["X0"], mask, d, a.steps, a.eot, a.restarts, sl)]
            else:
                gens = M.attack(model, D["X0"], mask, d, a.steps, a.eot, a.restarts)
            for Xa in gens:
                fooled |= (p_attack(model, Xa, a.check_draws) / a.check_draws) <= 0.5
            f = fooled & caught
            viol = int((f & cert[d]).sum())
            cf = wilson(int(f.sum()), max(int(caught.sum()), 1))
            print("   delta %.2f | strong attack: fooled %.3f of caught [%.3f, %.3f] | certified AND fooled: %d (must be 0)"
                  % (d, f.sum() / max(caught.sum(), 1), cf[0], cf[1], viol), flush=True)
            add(nz, d, "fooled_share_caught", float(f.sum() / max(caught.sum(), 1)), *cf)
            add(nz, d, "violations", viol)
        SpikeFn.SLOPE = 25.0
        report["runs"][str(nz)] = {"val": va, "acc": acc, "detection": det, "false_alarm": fa,
                                   "caught": float(caught.mean())}
        pd.DataFrame(rows).to_csv(tag + "_results.csv", index=False)
    json.dump(report, open(tag + "_report.json", "w"))
    print("\nSTEP 14 DONE. Saved %s_results.csv, %s_report.json" % (tag, tag))


if __name__ == "__main__":
    sys.exit(main())
