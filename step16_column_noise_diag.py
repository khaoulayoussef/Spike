"""
SpikeCheck step 16 (idea 3, journal version; NOT in the IJCNN paper): DIAGNOSTIC for per-column noise.

QUESTION (plain words)
  Today every movable column gets the same Gaussian noise (sigma = 0.5). Is that wasteful?
  Some columns may matter a lot for the detector (noise on them hurts accuracy), others may be almost ignored
  (noise on them is free). If so, we could give each column its own sigma_j and get a stronger guarantee for the
  same accuracy. Here we only LOOK: nothing is retrained with new noise (that is step 2 of idea 3).

WHAT IT DOES (one trained Gaussian MLP, sigma 0.5 on all 14 movable columns, UNSW-NB15 level L1, no TTL)
  For each movable column j and each factor f in --factors, the TEST-TIME noise of column j alone becomes
  f * 0.5 (all other movable columns stay at 0.5). The base network is not changed.
  We measure on the same data as step 7a:
    accuracy / detection / false alarms (half 1), share of attack records caught, share CERTIFIED.
  Also a gradient ranking: mean |d(attack score)/d(column)| on attack records (a ranking, not a proof).

THE CERTIFICATE WITH ONE sigma_j PER COLUMN (Cohen 2019 after "whitening")
  Smoothing with independent Gaussian noise of standard deviation sigma_j on column j. A disguise that moves column j
  by at most delta has whitened size  sqrt( sum_j (delta / sigma_j)^2 ) = delta * sqrt( sum_j sigma_j^-2 ).
  The answer 'attack' is kept for every disguise in the box when
        delta * sqrt( sum_j sigma_j^-2 )  <=  Phi^-1( p_low )
  (p_low: Clopper-Pearson lower bound from the draws). With the same sigma on all m columns this is exactly
  the rule of step 7a (delta*sqrt(m) <= sigma*Phi^-1(p_low)). A movable column with sigma_j = 0 cannot be certified.
  The certificate is valid for ANY noise used at test time, because the noise defines the smoothed classifier.

HOW TO RUN (folder D:\\spk\\spikecheck\\results, (spk) active):  see ..\\run_step16_diag.bat   (smoke test: add smoke)
Saves: step16_diag_unsw_L1_s<seed>_results.csv
"""
import argparse
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import norm

import step7a_mlp_gaussian as M
from step4k_spikecert import lower_bound


@torch.no_grad()
def smoothed_pred(net, X, sig, passes=11, bs=4096):
    out = []
    for i in range(0, len(X), bs):
        xb = X[i:i + bs]
        s = 0
        for _ in range(passes):
            s = s + F.softmax(net(xb + torch.randn_like(xb) * sig), dim=1)
        out.append(s.argmax(1))
    return torch.cat(out)


@torch.no_grad()
def attack_counts(net, X, sig, draws, bs=2048):
    out = []
    for i in range(0, len(X), bs):
        xb = X[i:i + bs]
        k = torch.zeros(len(xb), device=X.device)
        for _ in range(draws):
            k += (net(xb + torch.randn_like(xb) * sig).argmax(1) == 1).float()
        out.append(k)
    return torch.cat(out).cpu().numpy()


def grad_sensitivity(net, X, cidx, limit=3000):
    """mean |d(logit attack - logit normal)/d x_j| on the given rows, no noise (a ranking of the columns)"""
    x = X[:limit].clone().requires_grad_(True)
    z = net(x)
    g, = torch.autograd.grad((z[:, 1] - z[:, 0]).sum(), x)
    return g.abs().mean(0).cpu().numpy()[cidx]


def evaluate(net, D, sig_full, cidx, sig_cols, deltas, draws, alpha):
    """returns metrics for one noise setting; sig_cols = sigma of the movable columns (array of length m)"""
    pred = smoothed_pred(net, D["X1"], sig_full).cpu().numpy()
    y = D["y1_np"]
    acc, det, fa = float((pred == y).mean()), float(pred[y == 1].mean()), float(pred[y == 0].mean())
    k = attack_counts(net, D["X0"], sig_full, draws)
    plow = lower_bound(k, draws, alpha)
    caught = (k / draws) > 0.5
    plow_c = np.clip(plow, 0.0, 1 - 1e-12)
    zero = bool((sig_cols <= 0).any())
    cost = np.inf if zero else float(np.sqrt(np.sum(1.0 / sig_cols ** 2)))
    res = dict(acc=acc, det=det, fa=fa, caught=float(caught.mean()), cost=cost)
    for d in deltas:
        cert = caught & (plow_c > 0.5) & (norm.ppf(plow_c) >= d * cost) if not zero else np.zeros(len(k), bool)
        res["cert@%.2f" % d] = float(cert.mean())
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sigma", type=float, default=0.5, help="noise of the trained network (all movable columns)")
    ap.add_argument("--factors", type=float, nargs="+", default=[0.25, 0.5, 2.0, 4.0])
    ap.add_argument("--deltas", type=float, nargs="+", default=[0.05, 0.10])
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--alpha", type=float, default=0.001)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--lr", type=float, default=0.002)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    a.data, a.level, a.no_ttl = "unsw", "L1", True
    if a.smoke:
        a.n, a.draws, a.epochs, a.hidden, a.factors = 60, 40, 2, 32, [0.5, 2.0]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", dev)
    D = M.load_data(a, dev)
    cols, cidx, dim, mask = D["cols"], D["cidx"], D["dim"], D["mask"]
    m = len(cols)
    torch.manual_seed(a.seed)
    model = M.MLP(dim, a.hidden, a.sigma, mask).to(dev)
    va = M.train(model, D["Xtr"], D["ytr"], D["Xva"], D["yva"], a.epochs, a.lr, a.batch)
    model.eval()
    for p_ in model.parameters():
        p_.requires_grad_(False)
    net = model.net
    print("trained: val %.4f | %d movable columns" % (va, m))
    sens = grad_sensitivity(net, D["X1"][torch.tensor(D["y1_np"] == 1, device=dev)], cidx)
    rank = np.argsort(-sens)
    print("gradient ranking (a ranking, not a proof):")
    for r, j in enumerate(rank):
        print("  %2d. %-18s %.4f" % (r + 1, cols[j], sens[j]))
    rows = []
    base_cols = np.full(m, a.sigma)
    sig_full = lambda sc: _full(sc, dim, cidx, dev)
    t0 = time.time()
    base = evaluate(net, D, sig_full(base_cols), cidx, base_cols, a.deltas, a.draws, a.alpha)
    rows.append(dict(seed=a.seed, column="ALL", factor=1.0, sigma_j=a.sigma, grad_sens=np.nan, **base))
    print("\nbaseline (all columns sigma %.2f): acc %.4f det %.3f fa %.3f caught %.3f | %s" % (
        a.sigma, base["acc"], base["det"], base["fa"], base["caught"],
        " ".join("cert@%.2f %.3f" % (d, base["cert@%.2f" % d]) for d in a.deltas)), flush=True)
    for j in range(m):
        for f in a.factors:
            sc = base_cols.copy()
            sc[j] = a.sigma * f
            r = evaluate(net, D, sig_full(sc), cidx, sc, a.deltas, a.draws, a.alpha)
            rows.append(dict(seed=a.seed, column=cols[j], factor=f, sigma_j=sc[j], grad_sens=sens[j], **r))
            print("  %-16s x%-4g | acc %.4f (%+.4f) fa %.3f caught %.3f | %s [%.0f s]" % (
                cols[j], f, r["acc"], r["acc"] - base["acc"], r["fa"], r["caught"],
                " ".join("cert@%.2f %.3f" % (d, r["cert@%.2f" % d]) for d in a.deltas), time.time() - t0), flush=True)
        pd.DataFrame(rows).to_csv("step16_diag_unsw_L1_s%d%s_results.csv" % (a.seed, "_smoke" if a.smoke else ""),
                                  index=False)
    print("\nSTEP 16 DIAG DONE. Saved step16_diag_unsw_L1_s%d%s_results.csv" % (a.seed, "_smoke" if a.smoke else ""))


def _full(sig_cols, dim, cidx, dev):
    s = torch.zeros(dim, device=dev)
    s[cidx] = torch.tensor(sig_cols, dtype=torch.float32, device=dev)
    return s


if __name__ == "__main__":
    sys.exit(main())
