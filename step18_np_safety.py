"""
SpikeCheck step 18 (journal version only; NOT in the IJCNN paper): SAFETY TEST of the Neyman-Pearson (NP) certificate.

QUESTION (plain words)
  Step 17 computed a new certificate (NP) that certifies many more attack records than the paper's TV rule, for example
  at box size delta 0.20 and 0.30 where TV certifies none. A certificate is only worth something if nobody can break it.
  So we do here what the paper does for TV: for every record, a strong attacker (PGD with expectation over the random
  spikes, two slopes, two random starts) looks for a disguise INSIDE the box that makes the detector say "normal".
  A record that is certified by NP AND fooled by the attacker would show a bug or a wrong proof. The count must be 0.
SAME PROTOCOL as step 8a / step 14 (same attack, same 500 fresh draws to judge a disguise), same models, data and
records as step 17 (UNSW-NB15, level L1, no TTL). The model is trained again with the same seed in this run; the
certificates (TV and NP) and the attack are computed on this very model, so the comparison is consistent.
HOW TO RUN (folder results, (spk) active):  ..\run_step18_np_safety.bat   (smoke test: add smoke)
Saves step18_<model>_unsw_L1_s<seed>_results.csv
"""
import argparse
import sys
import time

import numpy as np
import pandas as pd
import torch

import step7a_mlp_gaussian as M
from step3_train_models import SpikeFn, train as snn_train
from step9_bernoulli_mlp import BernMLP
from step4k_spikecert import CertSNN, attack as snn_attack, lower_bound, p_attack, tv_bound
from step8a_rigor import wilson
from step17_np_certificate import np_bounds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["snn", "mlpb"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gamma", type=float, default=0.4)
    ap.add_argument("--deltas", type=float, nargs="+", default=[0.10, 0.20, 0.30])
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--n0", type=int, default=101)
    ap.add_argument("--draws", type=int, default=1000)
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
    ap.add_argument("--h", type=float, default=1e-3)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    a.data, a.level, a.no_ttl = "unsw", "L1", True
    if a.smoke:
        a.n, a.n0, a.draws, a.check_draws, a.steps, a.eot, a.restarts = 40, 11, 40, 20, 3, 2, 2
        a.slopes, a.epochs, a.hidden, a.deltas = [25.0], 2, 32, [0.10, 0.20]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    D = M.load_data(a, dev)
    mask, cidx = D["mask"], D["cidx"]
    xm = D["X0_np"][:, cidx]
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
    kc = p_attack(model, D["X0"], a.n0)
    caught = kc > a.n0 / 2
    kb = p_attack(model, D["X0"], a.draws)
    plow = lower_bound(kb, a.draws, a.alpha)
    N = len(caught)
    print("model %s seed %d | val %.4f | %d attack records, caught %.3f | [%.0f s]"
          % (a.model, a.seed, va, N, caught.mean(), time.time() - t0), flush=True)
    rows = []
    for d in a.deltas:
        tvb = plow - tv_bound(xm, a.gamma, d, a.T)
        npb = np_bounds(xm, plow, a.gamma, a.T, d, a.h)
        c_tv = caught & (tvb > 0.5)
        c_np = caught & (npb > 0.5)
        fooled = np.zeros(N, bool)
        for sl in a.slopes:
            for Xa in snn_attack(model, D["X0"], mask, d, a.steps, a.eot, a.restarts, sl):
                fooled |= (p_attack(model, Xa, a.check_draws) / a.check_draws) <= 0.5
        SpikeFn.SLOPE = 25.0
        f = fooled & caught
        v_tv, v_np = int((f & c_tv).sum()), int((f & c_np).sum())
        n_np = max(int(c_np.sum()), 1)
        cf = wilson(int(f.sum()), max(int(caught.sum()), 1))
        print("  delta %.2f | caught %.3f | certified TV %.3f NP %.3f | fooled %.3f of caught [%.3f, %.3f] | "
              "certified AND fooled: TV %d, NP %d (must be 0) | fooled among NP-certified %d of %d | [%.0f s]"
              % (d, caught.mean(), c_tv.mean(), c_np.mean(), f.sum() / max(caught.sum(), 1), cf[0], cf[1],
                 v_tv, v_np, v_np, int(c_np.sum()), time.time() - t0), flush=True)
        rows.append(dict(model=a.model, seed=a.seed, delta=d, n=N, caught=float(caught.mean()),
                         cert_tv=float(c_tv.mean()), cert_np=float(c_np.mean()),
                         fooled_of_caught=float(f.sum() / max(caught.sum(), 1)), f_lo=cf[0], f_hi=cf[1],
                         viol_tv=v_tv, viol_np=v_np, n_cert_np=int(c_np.sum())))
        pd.DataFrame(rows).to_csv("step18_%s_unsw_L1_s%d%s_results.csv" % (a.model, a.seed, "_smoke" if a.smoke else ""), index=False)
    print("\nSTEP 18 DONE. Saved step18_%s_unsw_L1_s%d%s_results.csv" % (a.model, a.seed, "_smoke" if a.smoke else ""))


if __name__ == "__main__":
    sys.exit(main())
