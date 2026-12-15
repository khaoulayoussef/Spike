"""
SpikeCheck - Step 4k: SpikeCert, a first PROOF for the random-spike SNN (prototype, level L1)

IDEA (in plain words)
  The SNN turns each value x (0..1) into random spikes: at every time step a spike appears with
  probability x. An attacker who changes x a little changes the SPIKE PROBABILITY a little, so the
  random spike pattern changes only a little (its "statistical distance" is small).
  If our network says "attack" with probability well above 50% on the original record, and the
  distance between the spike patterns of the original and of ANY disguised record is small enough,
  then the network MUST still say "attack" for every disguise. This is a guarantee (a certificate),
  not an attack test.
  Three points that make it fit traffic data:
    1. only the columns the attacker can really move (level L1 = 5 columns) are random spikes with a
       moved probability; the other columns are the same for the record and its disguise, so they
       cost nothing in the certificate.
    2. a NOISE FLOOR gamma: the spike probability is p = gamma + (1-2*gamma)*x, so it never touches
       0 or 1. (A column at 0 can never spike; if the attacker moves it to 0.02 the spike pattern
       betrays him at once; with a floor this jump is small.) gamma = 0 is the CONTROL: no floor.
    3. the bound uses the true box of the attacker (each movable column changes by at most delta,
       and stays in 0..1) and the 3 best of the standard bounds (Hellinger, Pinsker both ways).
  The probability of "attack" is measured by many random draws (default 1000) and replaced by a safe
  lower value (Clopper-Pearson, error 0.001).

WHAT IT PRINTS FOR EACH gamma
  clean accuracy of the smoothed network (majority of random draws), attack records caught,
  share of attack records CERTIFIED for delta = 0.01 ... 0.1 (delta is the largest change of one
  movable column, in the encoded 0..1 units of the earlier steps), and the median certified radius.
  Then a safety test: the strong attack (PGD + EOT, 2 slopes, 2 starts) inside the same box; the
  number of records that were certified AND still fooled must be 0 (else there is a bug).

LIMITS TO KEEP IN MIND (we will write them in the article)
  - the guarantee is for the box on the encoded L1 columns (a superset of valid traffic changes),
    and for ONE level (L1); L2 and L3 have more columns and the certificate shrinks quickly.
  - it certifies attack records only (evasion), not the false alarms.
  - small deltas only: the distance grows with the square root of (columns x time steps).

HOW TO RUN (folder results, after step 3d), one line at a time:
      python ..\\step4k_spikecert.py --seed 0
  Quick check:  python ..\\step4k_spikecert.py --smoke
  Saves: step4k_results.csv, step4k_report.json
"""
import argparse
import json
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from step2_project_is_valid import allowed_to_change, load_nslkdd
from step3_train_models import NUMERIC, SNN, Encoder, SpikeFn, find_file, predict, train
from testsplit import half_split


def code(x, mask, g):
    """spike probability: noise floor on the movable columns, the plain value elsewhere"""
    return torch.where(mask > 0, g + (1 - 2 * g) * x, x)


class CertSNN(SNN):
    def __init__(self, d_in, h, T, gamma, mask):
        super().__init__(d_in, h, T=T)
        self.gamma = gamma
        self.register_buffer("mask", mask.clone())

    def spikes_prob(self, x):
        return code(x, self.mask, self.gamma)

    def forward(self, x, st=False):
        B = x.shape[0]
        m1 = torch.zeros(B, self.fc1.out_features, device=x.device)
        m2 = torch.zeros(B, self.fc2.out_features, device=x.device)
        mo = torch.zeros(B, 2, device=x.device)
        logits = torch.zeros(B, 2, device=x.device)
        p = self.spikes_prob(x)
        for _ in range(self.T):
            if st:      # straight-through: gradient flows to the input probability
                s0 = p + (torch.bernoulli(p.detach()) - p).detach()
            else:
                s0 = torch.bernoulli(p)
            m1 = self.beta * m1 + self.fc1(s0)
            s1 = SpikeFn.apply(m1 - self.thr)
            m1 = m1 - s1 * self.thr
            m2 = self.beta * m2 + self.fc2(s1)
            s2 = SpikeFn.apply(m2 - self.thr)
            m2 = m2 - s2 * self.thr
            mo = self.beta * mo + self.fc3(s2)
            logits = logits + mo
        return logits / self.T


@torch.no_grad()
def p_attack(model, X, draws, bs=2048):
    """share of random draws in which ONE pass says 'attack' (class 1)"""
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        xb = X[i:i + bs]
        k = torch.zeros(len(xb), device=X.device)
        for _ in range(draws):
            k += (model(xb).argmax(1) == 1).float()
        out.append(k)
    return torch.cat(out).cpu().numpy()          # counts


def lower_bound(k, N, alpha):
    try:
        from scipy.stats import beta
        low = np.where(k <= 0, 0.0, beta.ppf(alpha, np.maximum(k, 1e-9), N - k + 1))
        return np.nan_to_num(low)
    except ImportError:                          # Hoeffding, a little looser
        return np.maximum(k / N - np.sqrt(np.log(1 / alpha) / (2 * N)), 0.0)


def tv_bound(xm, gamma, delta, T):
    """upper bound of the distance (total variation) between the spike patterns of the record and of
    ANY disguise in the box of size delta. xm: (N, k) encoded values of the movable columns."""
    p = gamma + (1 - 2 * gamma) * xm
    qs = [gamma + (1 - 2 * gamma) * np.clip(xm + s * delta, 0, 1) for s in (-1, 1)]
    e = 1e-12

    def bc(a, b):
        return np.sqrt(a * b) + np.sqrt((1 - a) * (1 - b))

    def kl(a, b):
        a = np.clip(a, 0, 1)
        b = np.clip(b, e, 1 - e)
        with np.errstate(divide="ignore", invalid="ignore"):
            t1 = np.where(a > 0, a * np.log(np.maximum(a, e) / b), 0.0)
            t2 = np.where(a < 1, (1 - a) * np.log(np.maximum(1 - a, e) / (1 - b)), 0.0)
        return t1 + t2

    bcw = np.minimum(bc(p, qs[0]), bc(p, qs[1]))
    logbc = T * np.log(np.maximum(bcw, e)).sum(1)
    tv_h = np.sqrt(np.clip(1 - np.exp(2 * logbc), 0, 1))
    k1 = T * np.maximum(kl(p, qs[0]), kl(p, qs[1])).sum(1)
    k2 = T * np.maximum(kl(qs[0], p), kl(qs[1], p)).sum(1)
    return np.minimum.reduce([tv_h, np.sqrt(k1 / 2), np.sqrt(k2 / 2), np.ones(len(xm))])


def attack(model, X0, mask, eps, steps, eot, restarts, slope):
    SpikeFn.SLOPE = slope
    outs = []
    target = torch.zeros(len(X0), dtype=torch.long, device=X0.device)
    alpha = 2.5 * eps / steps
    for r in range(restarts):
        x = X0.clone()
        if r > 0:
            x = (x + (torch.rand_like(x) * 2 - 1) * eps * mask).clamp(0, 1)
        for _ in range(steps):
            x.requires_grad_(True)
            loss = 0
            for _ in range(eot):
                loss = loss + F.cross_entropy(model(x, st=True), target, reduction="sum")
            g, = torch.autograd.grad(loss, x)
            x = x.detach() - alpha * g.sign() * mask
            x = torch.min(torch.max(x, X0 - eps), X0 + eps).clamp(0, 1)
        outs.append(x.detach())
    SpikeFn.SLOPE = 25.0
    return outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--level", default="L1")
    ap.add_argument("--gammas", type=float, nargs="+", default=[0.0, 0.1, 0.2])
    ap.add_argument("--deltas", type=float, nargs="+", default=[0.01, 0.02, 0.03, 0.05, 0.1])
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--check-draws", type=int, default=500)
    ap.add_argument("--alpha", type=float, default=0.001)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--eot", type=int, default=4)
    ap.add_argument("--restarts", type=int, default=2)
    ap.add_argument("--slopes", type=float, nargs="+", default=[25.0, 5.0])
    ap.add_argument("--snn-epochs", type=int, default=30)
    ap.add_argument("--report3d", default="step3d_report.json")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        a.n, a.draws, a.check_draws, a.steps, a.eot, a.restarts = 60, 40, 20, 3, 2, 2
        a.gammas, a.deltas, a.slopes, a.snn_epochs = [0.0, 0.1], [0.02, 0.05], [25.0], 2
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", dev)
    rep = json.load(open(a.report3d))
    st = rep["settings"]
    T = st["T"]
    train_df = load_nslkdd(find_file("KDDTrain+.txt"))
    test_df = load_nslkdd(find_file("KDDTest+.txt"))
    if a.smoke:
        train_df = train_df.sample(8000, random_state=0).reset_index(drop=True)
        test_df = test_df.sample(3000, random_state=0).reset_index(drop=True)
    enc = Encoder().fit(train_df)
    Xall = enc.transform(train_df)
    yall = (train_df["label"] != "normal").to_numpy().astype(np.int64)
    half1 = half_split(test_df["label"].to_numpy())
    yte = (test_df["label"] != "normal").to_numpy().astype(np.int64)
    seed = a.seed
    rng = np.random.default_rng(seed)
    va_mask = np.zeros(len(yall), dtype=bool)
    for c in (0, 1):
        idx = np.where(yall == c)[0]
        va_mask[rng.choice(idx, size=int(0.2 * len(idx)), replace=False)] = True
    Xtr = torch.tensor(Xall[~va_mask], device=dev)
    ytr = torch.tensor(yall[~va_mask], device=dev)
    Xva = torch.tensor(Xall[va_mask], device=dev)
    yva = torch.tensor(yall[va_mask], device=dev)
    h = rep["seeds"][str(seed)]["B"]["snn"]["hidden"]

    cols = [c for c in allowed_to_change(a.level) if c in NUMERIC]
    cidx = [NUMERIC.index(c) for c in cols]
    mask = torch.zeros(enc.dim, device=dev)
    mask[cidx] = 1.0
    print("Level %s: %d movable columns: %s" % (a.level, len(cols), ", ".join(cols)))

    X1 = torch.tensor(enc.transform(test_df[half1].reset_index(drop=True)), device=dev)
    y1 = torch.tensor(yte[half1], device=dev)
    y = yte.astype(bool)
    pool = np.where((~half1) & y)[0]
    rng2 = np.random.default_rng(seed)
    idx = np.sort(rng2.choice(pool, min(a.n, len(pool)), replace=False))
    X0_np = enc.transform(test_df.iloc[idx].reset_index(drop=True))
    X0 = torch.tensor(X0_np, device=dev)

    fine = np.linspace(0.0, 0.30, 301)
    rows, t0 = [], time.time()
    report = {"settings": vars(a), "gammas": {}}
    for g in a.gammas:
        torch.manual_seed(seed)
        model = CertSNN(enc.dim, h, T, g, mask).to(dev)
        va = train(model, Xtr, ytr, Xva, yva, a.snn_epochs, st["lr"], st["batch"])
        model.eval()
        for p_ in model.parameters():
            p_.requires_grad_(False)
        acc1 = float((predict(model, X1, 11) == y1).float().mean())
        k = p_attack(model, X0, a.draws)
        phat = k / a.draws
        plow = lower_bound(k, a.draws, a.alpha)
        caught = phat > 0.5
        print("\ngamma %.2f | val %.4f | smoothed accuracy half1 %.4f | attack records caught %.3f | [%.0f s]"
              % (g, va, acc1, caught.mean(), time.time() - t0), flush=True)
        xm = X0_np[:, cidx]
        # per-record certified radius on a fine grid
        radius = np.zeros(len(xm))
        for d in fine[1:]:
            ok = (plow - tv_bound(xm, g, d, T)) > 0.5
            radius = np.where(ok & (radius >= d - 1e-9 - (fine[1] - fine[0])), d, radius)
        gres = {"val": va, "acc_half1": acc1, "caught": float(caught.mean()),
                "median_radius_caught": float(np.median(radius[caught])) if caught.any() else 0.0}
        print("   median certified radius among caught records: %.3f   (share with radius > 0: %.3f)"
              % (gres["median_radius_caught"], float((radius[caught] > 0).mean()) if caught.any() else 0))
        cert_at = {}
        for d in a.deltas:
            cert = (plow - tv_bound(xm, g, d, T)) > 0.5
            cert_at[d] = cert
            print("   delta %.2f | certified: %.3f of all attack records, %.3f of caught ones"
                  % (d, cert.mean(), cert[caught].mean() if caught.any() else 0), flush=True)
            rows.append(dict(seed=seed, gamma=g, delta=d, what="certified_share_all", value=float(cert.mean())))
            rows.append(dict(seed=seed, gamma=g, delta=d, what="certified_share_caught",
                             value=float(cert[caught].mean()) if caught.any() else 0.0))
        # safety test: strong attack in the same box
        for d in a.deltas:
            fooled = np.zeros(len(X0_np), bool)
            for sl in a.slopes:
                for Xa in attack(model, X0, mask, d, a.steps, a.eot, a.restarts, sl):
                    pa = p_attack(model, Xa, a.check_draws) / a.check_draws
                    fooled |= pa <= 0.5
            succ = float((fooled & caught).sum() / max(caught.sum(), 1))
            viol = int((fooled & cert_at[d]).sum())
            print("   delta %.2f | strong attack: fooled %.3f of caught records | certified AND fooled: %d (must be 0)"
                  % (d, succ, viol), flush=True)
            rows.append(dict(seed=seed, gamma=g, delta=d, what="attack_success_caught", value=succ))
            rows.append(dict(seed=seed, gamma=g, delta=d, what="violations", value=viol))
        report["gammas"][str(g)] = gres
        pd.DataFrame(rows).to_csv("step4k_results.csv", index=False)
    json.dump(report, open("step4k_report.json", "w"))
    print("\nSTEP 4K DONE. Saved step4k_results.csv, step4k_report.json")


if __name__ == "__main__":
    sys.exit(main())
