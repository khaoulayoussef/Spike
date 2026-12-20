"""
SpikeCheck step 9b: HOW LOOSE is our total-variation bound at the real sizes (14 movable columns, T=20)?

For real attack records we compare
  tau   = the bound used in the paper (Le Cam / Pinsker), and
  tv_mc = a Monte-Carlo ESTIMATE of the true distance (total variation) between the spike patterns of the record
          and of a disguise at a corner of the box (for each column we take the corner that the bound treats
          as worst, i.e. the one with the smallest Bhattacharyya coefficient).
tv_mc is an estimate (error about 0.003), NOT a proof, and a corner is not every disguise in the box: it only shows
how far below tau the real distance can be. If tv_mc is much smaller than tau, a tighter certificate could certify more.

Run (folder results, (spk) active):  python ..\\tv_looseness.py --data unsw --level L1 --no-ttl
"""
import argparse
import numpy as np
import torch

import step7a_mlp_gaussian as M
from step4k_spikecert import tv_bound


def mc_tv(p, q, T, S, dev):
    """p, q: (m,) spike probabilities of one record and of its disguise; TV between the two product laws over T steps
    = E_P[(1 - Q/P)+], estimated with S samples."""
    p = torch.tensor(p, dtype=torch.float64, device=dev)
    q = torch.tensor(q, dtype=torch.float64, device=dev)
    e = 1e-12
    p, q = p.clamp(e, 1 - e), q.clamp(e, 1 - e)
    out = 0.0
    for _ in range(S // 5000):
        s = torch.bernoulli(p.expand(5000, T, len(p)).contiguous())
        llr = (s * torch.log(q / p) + (1 - s) * torch.log((1 - q) / (1 - p))).sum((1, 2))
        out += torch.clamp(1 - torch.exp(llr), min=0).sum().item()
    return out / S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=["nsl", "unsw"], default="unsw")
    ap.add_argument("--level", default="L1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--no-ttl", action="store_true")
    ap.add_argument("--records", type=int, default=100)
    ap.add_argument("--samples", type=int, default=40000)
    ap.add_argument("--T", type=int, default=20)
    ap.add_argument("--gammas", type=float, nargs="+", default=[0.3, 0.4])
    ap.add_argument("--deltas", type=float, nargs="+", default=[0.03, 0.05, 0.10])
    a = ap.parse_args()
    a.smoke = False
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    D = M.load_data(a, dev)
    xm = D["X0_np"][:, D["cidx"]][:a.records]
    print("\nrecords:", len(xm), "| movable columns:", xm.shape[1], "| T =", a.T, "| MC samples:", a.samples)
    print("certificate passes when p_low - tv > 0.5; p_low is at most 0.993, so a record can pass only if tv < 0.493\n")
    print("gamma  delta | mean tau  mean tv_mc | share with tau<0.493  share with tv_mc<0.493")
    for g in a.gammas:
        for d in a.deltas:
            tau = tv_bound(xm, g, d, a.T)
            p = g + (1 - 2 * g) * xm
            qs = [g + (1 - 2 * g) * np.clip(xm + s * d, 0, 1) for s in (-1, 1)]
            bc = lambda u, v: np.sqrt(u * v) + np.sqrt((1 - u) * (1 - v))
            use_minus = bc(p, qs[0]) <= bc(p, qs[1])
            q = np.where(use_minus, qs[0], qs[1])
            tv = np.array([mc_tv(p[i], q[i], a.T, a.samples, dev) for i in range(len(xm))])
            print("%.2f   %.2f  | %.3f     %.3f      | %.2f                  %.2f"
                  % (g, d, tau.mean(), tv.mean(), (tau < 0.493).mean(), (tv < 0.493).mean()), flush=True)


if __name__ == "__main__":
    main()
