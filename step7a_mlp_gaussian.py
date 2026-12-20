"""
SpikeCheck - Step 7a: the CONTROL that decides the article: an ordinary MLP with Gaussian noise

WHY (in plain words)
  Our SNN gets its guarantee because its input is turned into random spikes (a noise floor gamma on
  the columns the attacker can move). A reviewer will ask: "is it the SPIKING network that helps, or
  just the NOISE?"  To answer, we take an ordinary network (an MLP, same width and depth as the SNN),
  we add Gaussian noise ONLY on the same movable columns (in training and at test time), and we
  certify it on the SAME data, the SAME levels (same movable columns), the SAME box (delta), the
  SAME records, the SAME number of random draws and the SAME error level.
  Then we compare the SNN and the MLP AT EQUAL ACCURACY (we try several noise sizes sigma and look
  at the one whose accuracy is closest to the SNN's).

TWO CERTIFICATES FOR THE MLP (both are rigorous, up to the error alpha of the draws)
  Cohen (2019): the smoothed MLP keeps the answer "attack" for every disguise whose l2 size is at most
    sigma * Phi^-1(p_low). A box of size delta on m movable columns has l2 size at most delta*sqrt(m)
    (clipping to 0..1 only makes it smaller), so we certify when delta*sqrt(m) <= sigma*Phi^-1(p_low).
    This is the best known rule for Gaussian noise (the MLP gets its BEST chance).
  Same rule as the SNN ("total variation"): certify when p_low - TV > 0.5 with
    TV = 2*Phi(delta*sqrt(m)/(2*sigma)) - 1 (exact distance between two Gaussians that differ by delta*sqrt(m)).
    This one is looser than Cohen's, but it is the SAME type of argument as for the SNN, so it
    separates "the network" from "the certificate".

SAFETY TEST  the strong attack (PGD + EOT, 2 random starts) inside the same box against the smoothed
  MLP; the number of records certified (Cohen) AND still fooled must be 0, else there is a bug.

WHAT IT PRINTS  for each sigma: smoothed accuracy on half 1 (detection, false alarms), attack records
  caught, median certified radius (per column, in the same units as delta), certified share (both
  rules) and fooled share for every delta. At the end a table sigma -> accuracy, and the sigma
  closest to --target-acc (give the SNN accuracy, e.g. 0.805 for UNSW L1 gamma 0.4).

HOW TO RUN (folder results, after the data are in place), one line at a time:
      python ..\\step7a_mlp_gaussian.py --data unsw --level L1 --no-ttl --seed 0 --target-acc 0.805
      python ..\\step7a_mlp_gaussian.py --data unsw --level L2 --no-ttl --seed 0 --target-acc 0.809
      python ..\\step7a_mlp_gaussian.py --data nsl  --level L1 --seed 0
  Quick check:  python ..\\step7a_mlp_gaussian.py --data unsw --level L1 --no-ttl --smoke
  Saves: step7a_<data>_<level>_s<seed>[_nottl]_results.csv and ..._report.json (one pair for each run)
"""
import argparse
import json
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import norm

import step5a_unsw_spikecert as U
from step2_project_is_valid import allowed_to_change, load_nslkdd
from step3_train_models import NUMERIC, Encoder, find_file
from step4k_spikecert import lower_bound
from testsplit import half_split as nsl_half_split


class MLP(nn.Module):
    """same width and depth as the SNN (d -> h -> h -> 2); Gaussian noise on the movable columns,
    ALWAYS on (training and test): this network is the smoothed one."""

    def __init__(self, d, h, sigma, mask):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 2))
        self.sigma = sigma
        self.register_buffer("mask", mask.clone())

    def forward(self, x):
        if self.sigma > 0:
            x = x + torch.randn_like(x) * self.sigma * self.mask
        return self.net(x)


@torch.no_grad()
def predict(model, X, passes=11, batch=4096):
    model.eval()
    out = []
    for i in range(0, len(X), batch):
        xb = X[i:i + batch]
        s = 0
        for _ in range(passes):
            s = s + F.softmax(model(xb), dim=1)
        out.append(s.argmax(1))
    return torch.cat(out)


def train(model, Xtr, ytr, Xva, yva, epochs, lr, batch):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best, best_state = -1.0, None
    n = len(Xtr)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n, device=Xtr.device)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            loss = F.cross_entropy(model(Xtr[idx]), ytr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        va = float((predict(model, Xva, 1) == yva).float().mean())
        if va > best:
            best = va
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return best


@torch.no_grad()
def p_attack(model, X, draws, bs=2048):
    """number of random draws (out of `draws`) in which ONE pass says 'attack' (class 1)"""
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        xb = X[i:i + bs]
        k = torch.zeros(len(xb), device=X.device)
        for _ in range(draws):
            k += (model(xb).argmax(1) == 1).float()
        out.append(k)
    return torch.cat(out).cpu().numpy()


def attack(model, X0, mask, eps, steps, eot, restarts):
    """PGD + EOT inside the box: push the attack records toward the class 'normal'"""
    outs = []
    target = torch.zeros(len(X0), dtype=torch.long, device=X0.device)
    alpha = 2.5 * eps / steps
    model.eval()
    for r in range(restarts):
        x = X0.clone()
        if r > 0:
            x = (x + (torch.rand_like(x) * 2 - 1) * eps * mask).clamp(0, 1)
        for _ in range(steps):
            x.requires_grad_(True)
            loss = 0
            for _ in range(eot):
                loss = loss + F.cross_entropy(model(x), target, reduction="sum")
            g, = torch.autograd.grad(loss, x)
            x = x.detach() - alpha * g.sign() * mask
            x = torch.min(torch.max(x, X0 - eps), X0 + eps).clamp(0, 1)
        outs.append(x.detach())
    return outs


def rates(pred, y):
    return float((pred == y).mean()), float(pred[y == 1].mean()), float(pred[y == 0].mean())


def load_data(a, dev):
    """same data, same split, same movable columns as step 4k (NSL-KDD) and step 5a (UNSW-NB15)"""
    seed = a.seed
    if a.data == "cic":
        import cic_loader
        return cic_loader.load_cic(a, dev)
    if a.data == "nsl":
        tr = load_nslkdd(find_file("KDDTrain+.txt"))
        te = load_nslkdd(find_file("KDDTest+.txt"))
        if a.smoke:
            tr = tr.sample(8000, random_state=0).reset_index(drop=True)
            te = te.sample(3000, random_state=0).reset_index(drop=True)
        enc = Encoder().fit(tr)
        Xall = enc.transform(tr)
        yall = (tr["label"] != "normal").to_numpy().astype(np.int64)
        half1 = nsl_half_split(te["label"].to_numpy())
        yte = (te["label"] != "normal").to_numpy().astype(np.int64)
        cols = [c for c in allowed_to_change(a.level) if c in NUMERIC]
        cidx = [NUMERIC.index(c) for c in cols]
        dim = enc.dim
    else:
        tr = U.load_unsw("UNSW_NB15_training-set.csv")
        te = U.load_unsw("UNSW_NB15_testing-set.csv")
        if a.smoke:
            tr = tr.sample(8000, random_state=0).reset_index(drop=True)
            te = te.sample(6000, random_state=0).reset_index(drop=True)
        numeric = [c for c in tr.columns if c not in U.CATEGORICAL + U.NOT_INPUT]
        if a.no_ttl:
            numeric = [c for c in numeric if c not in U.TTL_COLS]
        enc = U.UEncoder(numeric).fit(tr)
        Xall = enc.transform(tr)
        yall = tr["label"].to_numpy().astype(np.int64)
        half1 = U.half_split(te["attack_cat"].to_numpy())
        yte = te["label"].to_numpy().astype(np.int64)
        cols = [c for c in U.LEVELS[a.level] if c in numeric]
        cidx = [numeric.index(c) for c in cols]
        dim = enc.dim
    print("Data %s | inputs %d dimensions | level %s: %d movable columns: %s"
          % (a.data, dim, a.level, len(cols), ", ".join(cols)))
    mask = torch.zeros(dim, device=dev)
    mask[cidx] = 1.0
    # same validation cut as the SNN runs
    rng = np.random.default_rng(seed)
    va_mask = np.zeros(len(yall), dtype=bool)
    for c in (0, 1):
        idx = np.where(yall == c)[0]
        va_mask[rng.choice(idx, size=int(0.2 * len(idx)), replace=False)] = True
    t = lambda z: torch.tensor(z, device=dev)
    X1_np = enc.transform(te[half1].reset_index(drop=True))
    pool = np.where((~half1) & (yte == 1))[0]
    rng2 = np.random.default_rng(seed)
    idx = np.sort(rng2.choice(pool, min(a.n, len(pool)), replace=False))
    X0_np = enc.transform(te.iloc[idx].reset_index(drop=True))
    return dict(Xtr=t(Xall[~va_mask]), ytr=t(yall[~va_mask]), Xva=t(Xall[va_mask]), yva=t(yall[va_mask]),
                X1=t(X1_np), y1_np=yte[half1], X0=t(X0_np), X0_np=X0_np, mask=mask, cols=cols,
                cidx=cidx, dim=dim, te=te, enc=enc, half1=half1, yte=yte, idx=idx, pool=pool)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=["nsl", "unsw"], default="unsw")
    ap.add_argument("--level", default="L1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sigmas", type=float, nargs="+", default=[0.05, 0.1, 0.2, 0.3, 0.5])
    ap.add_argument("--deltas", type=float, nargs="+", default=[0.01, 0.03, 0.05, 0.1])
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--check-draws", type=int, default=500)
    ap.add_argument("--alpha", type=float, default=0.001)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--eot", type=int, default=4)
    ap.add_argument("--restarts", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--lr", type=float, default=0.002)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--no-ttl", action="store_true")
    ap.add_argument("--target-acc", type=float, default=None,
                    help="accuracy of the SNN to match (the sigma closest to it is marked)")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        a.n, a.draws, a.check_draws, a.steps, a.eot, a.restarts = 60, 40, 20, 3, 2, 2
        a.sigmas, a.deltas, a.epochs, a.hidden = [0.1, 0.3], [0.02, 0.05], 2, 32
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", dev)
    D = load_data(a, dev)
    m = len(D["cols"])
    mask = D["mask"]
    seed = a.seed
    tag = "step7a_%s_%s_s%d%s" % (a.data, a.level, seed, "_nottl" if a.no_ttl else "")
    rows, t0 = [], time.time()
    report = {"settings": vars(a), "movable": D["cols"], "sigmas": {}}
    summary = []
    for sg in a.sigmas:
        torch.manual_seed(seed)
        model = MLP(D["dim"], a.hidden, sg, mask).to(dev)
        va = train(model, D["Xtr"], D["ytr"], D["Xva"], D["yva"], a.epochs, a.lr, a.batch)
        model.eval()
        for p_ in model.parameters():
            p_.requires_grad_(False)
        pred1 = predict(model, D["X1"], 11).cpu().numpy()
        acc1, det1, fa1 = rates(pred1, D["y1_np"])
        k = p_attack(model, D["X0"], a.draws)
        phat = k / a.draws
        plow = lower_bound(k, a.draws, a.alpha)
        caught = phat > 0.5
        print("\nsigma %.2f | val %.4f | smoothed accuracy half1 %.4f (detection %.3f, false alarms %.3f) "
              "| attack records caught %.3f | [%.0f s]"
              % (sg, va, acc1, det1, fa1, caught.mean(), time.time() - t0), flush=True)
        # Cohen radius, converted to the size of the box (per column): delta_max = sigma*Phi^-1(p_low)/sqrt(m)
        plow_c = np.clip(plow, 0.0, 1 - 1e-12)
        rad = np.where(plow_c > 0.5, sg * norm.ppf(plow_c) / np.sqrt(m), 0.0)
        med = float(np.median(rad[caught])) if caught.any() else 0.0
        print("   median certified radius among caught records (Cohen, per column): %.3f   (share with radius > 0: %.3f)"
              % (med, float((rad[caught] > 0).mean()) if caught.any() else 0))
        cert_c, cert_tv = {}, {}
        for d in a.deltas:
            l2 = d * np.sqrt(m)
            cert_c[d] = (plow_c > 0.5) & (sg * norm.ppf(plow_c) >= l2)
            tv = 2 * norm.cdf(l2 / (2 * sg)) - 1
            cert_tv[d] = (plow - tv) > 0.5
            print("   delta %.2f | certified (Cohen): %.3f of caught | certified (same rule as SNN, TV): %.3f of caught"
                  % (d, cert_c[d][caught].mean() if caught.any() else 0,
                     cert_tv[d][caught].mean() if caught.any() else 0), flush=True)
            for what, c in (("certified_caught_cohen", cert_c[d]), ("certified_caught_tv", cert_tv[d])):
                rows.append(dict(seed=seed, data=a.data, level=a.level, sigma=sg, delta=d, what=what,
                                 value=float(c[caught].mean()) if caught.any() else 0.0))
        for d in a.deltas:
            fooled = np.zeros(len(D["X0_np"]), bool)
            for Xa in attack(model, D["X0"], mask, d, a.steps, a.eot, a.restarts):
                pa = p_attack(model, Xa, a.check_draws) / a.check_draws
                fooled |= pa <= 0.5
            succ = float((fooled & caught).sum() / max(caught.sum(), 1))
            viol = int((fooled & cert_c[d]).sum())
            print("   delta %.2f | strong attack: fooled %.3f of caught records | certified AND fooled: %d (must be 0)"
                  % (d, succ, viol), flush=True)
            rows.append(dict(seed=seed, data=a.data, level=a.level, sigma=sg, delta=d, what="attack_success_caught", value=succ))
            rows.append(dict(seed=seed, data=a.data, level=a.level, sigma=sg, delta=d, what="violations", value=viol))
        rows.append(dict(seed=seed, data=a.data, level=a.level, sigma=sg, delta=0.0, what="acc_half1", value=acc1))
        rows.append(dict(seed=seed, data=a.data, level=a.level, sigma=sg, delta=0.0, what="false_alarm_half1", value=fa1))
        rows.append(dict(seed=seed, data=a.data, level=a.level, sigma=sg, delta=0.0, what="median_radius_caught", value=med))
        report["sigmas"][str(sg)] = {"val": va, "acc_half1": acc1, "detection_half1": det1,
                                     "false_alarm_half1": fa1, "caught": float(caught.mean()),
                                     "median_radius_caught": med}
        summary.append((sg, acc1, fa1, med))
        pd.DataFrame(rows).to_csv(tag + "_results.csv", index=False)
    print("\nSUMMARY (sigma -> smoothed accuracy, false alarms, median radius per column):")
    best = None
    if a.target_acc is not None:
        best = min(summary, key=lambda s: abs(s[1] - a.target_acc))[0]
    for sg, acc1, fa1, med in summary:
        print("   sigma %.2f | accuracy %.4f | false alarms %.3f | median radius %.3f%s"
              % (sg, acc1, fa1, med, "   <== closest to the SNN accuracy %.3f" % a.target_acc if sg == best else ""))
    report["closest_sigma"] = best
    json.dump(report, open(tag + "_report.json", "w"))
    print("\nSTEP 7A DONE. Saved %s_results.csv, %s_report.json" % (tag, tag))


if __name__ == "__main__":
    sys.exit(main())
