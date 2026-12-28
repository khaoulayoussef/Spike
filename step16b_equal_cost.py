"""
SpikeCheck step 16b (idea 3, journal version; NOT in the IJCNN paper): per-column noise at EQUAL certificate cost.

QUESTION (plain words)
  Step 16 showed that no single column is very sensitive to noise. Can we still win by giving 7 columns more
  noise (sigma 1.0) and 7 columns less (sigma 0.5)? More noise on some columns gives a better certificate BY ITSELF,
  so the fair comparison is against ONE sigma for all columns with the SAME certificate cost
  cost = sqrt(sum_j sigma_j^-2):  7 x 1.0 + 7 x 0.5  ->  cost 5.916  =  sigma 0.6325 on all 14 columns.

SETTINGS (UNSW-NB15, level L1, no TTL, Gaussian MLP, 14 movable columns; 3 seeds), each in two modes
  test_only : the network trained with sigma 0.5 everywhere (as in the paper) is smoothed with the new noise at test time
  retrained : a new network is trained with the same noise it will be tested with (the real test)
  A_uniform05   sigma 0.5 on all columns (the paper's setting, cost 7.483)
  C_uniform0632 sigma 0.6325 on all columns (cost 5.916)               <- the fair rival
  B_grad_low    sigma 1.0 on the 7 columns with the LOWEST gradient score (others 0.5)       (cost 5.916)
  B_meas_low    sigma 1.0 on the 7 columns whose noise x4 hurt accuracy LEAST (measured, as in step 16)
  D_meas_high   sigma 1.0 on the 7 columns whose noise x4 hurt accuracy MOST   (a control: the wrong columns)
  If B is not better than C (and D is not worse than B), per-column noise gives nothing. Certified share at several deltas.
HOW TO RUN (folder results, (spk) active):  ..\run_step16b_equal_cost.bat   (smoke test: add smoke)
Saves step16b_unsw_L1_s<seed>_results.csv
"""
import argparse
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import step7a_mlp_gaussian as M
from step16_column_noise_diag import evaluate, grad_sensitivity, _full


class VMLP(M.MLP):
    """MLP with one noise level per input column (training and test)."""

    def __init__(self, d, h, sigvec, mask):
        super().__init__(d, h, 1.0, mask)
        self.register_buffer("sv", sigvec.clone())

    def forward(self, x):
        return self.net(x + torch.randn_like(x) * self.sv)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--deltas", type=float, nargs="+", default=[0.10, 0.20, 0.30, 0.40])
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
        a.n, a.draws, a.epochs, a.hidden = 60, 40, 2, 32
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    D = M.load_data(a, dev)
    cols, cidx, dim, mask = D["cols"], D["cidx"], D["dim"], D["mask"]
    m = len(cols)
    half = m // 2
    t0 = time.time()
    # base network (sigma 0.5), used for test_only and to rank the columns
    torch.manual_seed(a.seed)
    base = M.MLP(dim, a.hidden, 0.5, mask).to(dev)
    M.train(base, D["Xtr"], D["ytr"], D["Xva"], D["yva"], a.epochs, a.lr, a.batch)
    base.eval()
    for p_ in base.parameters():
        p_.requires_grad_(False)
    net0 = base.net
    sens = grad_sensitivity(net0, D["X1"][torch.tensor(D["y1_np"] == 1, device=dev)], cidx)
    s05 = np.full(m, 0.5)
    ref = evaluate(net0, D, _full(s05, dim, cidx, dev), cidx, s05, [0.1], a.draws, a.alpha)["acc"]
    drop = np.zeros(m)
    for j in range(m):
        sc = s05.copy(); sc[j] = 2.0
        drop[j] = ref - evaluate(net0, D, _full(sc, dim, cidx, dev), cidx, sc, [0.1], max(a.draws // 5, 20), a.alpha)["acc"]
    order_g = np.argsort(sens)           # least sensitive first
    order_m = np.argsort(drop)           # least hurt first
    low_g, low_m, high_m = order_g[:half], order_m[:half], order_m[-half:]
    print("seed %d | 7 least gradient-sensitive: %s" % (a.seed, ", ".join(cols[j] for j in low_g)))
    print("        | 7 least hurt by noise x4:   %s" % ", ".join(cols[j] for j in low_m))
    print("        | 7 most hurt by noise x4:    %s" % ", ".join(cols[j] for j in high_m), flush=True)

    def vec(idx):
        v = np.full(m, 0.5); v[idx] = 1.0
        return v
    settings = [("A_uniform05", s05), ("C_uniform0632", np.full(m, 1 / np.sqrt(2.5))),
                ("B_grad_low", vec(low_g)), ("B_meas_low", vec(low_m)), ("D_meas_high", vec(high_m))]
    rows = []
    for name, sc in settings:
        for mode in ("test_only", "retrained"):
            if mode == "test_only":
                net = net0
            else:
                torch.manual_seed(a.seed)
                vm = VMLP(dim, a.hidden, _full(sc, dim, cidx, dev), mask).to(dev)
                M.train(vm, D["Xtr"], D["ytr"], D["Xva"], D["yva"], a.epochs, a.lr, a.batch)
                vm.eval()
                for p_ in vm.parameters():
                    p_.requires_grad_(False)
                net = vm.net
            r = evaluate(net, D, _full(sc, dim, cidx, dev), cidx, sc, a.deltas, a.draws, a.alpha)
            rows.append(dict(seed=a.seed, setting=name, mode=mode, **r))
            print("  %-14s %-9s cost %.3f | acc %.4f det %.3f fa %.3f caught %.3f | %s [%.0f s]" % (
                name, mode, r["cost"], r["acc"], r["det"], r["fa"], r["caught"],
                " ".join("cert@%.2f %.3f" % (d, r["cert@%.2f" % d]) for d in a.deltas), time.time() - t0), flush=True)
            pd.DataFrame(rows).to_csv("step16b_unsw_L1_s%d%s_results.csv" % (a.seed, "_smoke" if a.smoke else ""), index=False)
    print("\nSTEP 16B DONE. Saved step16b_unsw_L1_s%d%s_results.csv" % (a.seed, "_smoke" if a.smoke else ""))


if __name__ == "__main__":
    sys.exit(main())
