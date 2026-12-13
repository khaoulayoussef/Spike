"""
SpikeCheck - Step 4h: WHY is the SNN a little harder to fool? (mechanism test)

WHAT THIS DOES (in plain words)
  The SNN of step 3 has three special things:
    (1) its input is turned into RANDOM spikes (a value 0.8 spikes about 80% of the time);
    (2) its neurons are STEPS (fire or not fire, nothing in between);
    (3) it works over TIME (T = 20 small steps, the answer is the average).
  We train extra networks, all with the same size (same hidden units) and the same training,
  where ONE thing is removed, and give them all the same strong attack:
     SNN full      : the SNN of step 3 (reference, loaded from models\\)
     SNN no-random : same SNN, but the input is the plain value, no random spikes (still 20 steps)
     SNN one-step  : plain value, only 1 time step (a network of step neurons, no time)
     SNN rand 1st  : random spikes, only 1 time step
     MLP same size : an ordinary network with the same number of hidden units
  If a variant becomes as easy to fool as the MLP, the thing we removed is what gave
  the protection. If it stays hard to fool, that thing was not the reason.
  Success = share of records caught before the attack that now pass as normal, after project().
  Models are paired on half 1 of KDDTest+, attacks use half 2 (as in steps 4c and 4g).

HOW TO RUN (folder results, after steps 3d and 4g), one line at a time:
      python ..\\step4h_mechanism.py --seed 0
  Quick check:  python ..\\step4h_mechanism.py --smoke
  Saves: step4h_results.csv, step4h_report.json (overwritten at each seed: copy the screen output)
"""
import argparse
import json
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from step2_project_is_valid import allowed_to_change, load_nslkdd, project
from step3_train_models import MLP, NUMERIC, SNN, Encoder, SpikeFn, find_file, n_params, predict, train
from step4c_snn_strong import pgd
from testsplit import half_split


class SNNVar(SNN):
    """SNN with two switches: det_input (no random spikes) and T (number of time steps)."""

    def __init__(self, d_in, h, T=20, det_input=False):
        super().__init__(d_in, h, T=T)
        self.det_input = det_input

    def forward(self, x):
        B = x.shape[0]
        m1 = torch.zeros(B, self.fc1.out_features, device=x.device)
        m2 = torch.zeros(B, self.fc2.out_features, device=x.device)
        mo = torch.zeros(B, 2, device=x.device)
        logits = torch.zeros(B, 2, device=x.device)
        for _ in range(self.T):
            s0 = x if self.det_input else torch.bernoulli(x)
            m1 = self.beta * m1 + self.fc1(s0)
            s1 = SpikeFn.apply(m1 - self.thr)
            m1 = m1 - s1 * self.thr
            m2 = self.beta * m2 + self.fc2(s1)
            s2 = SpikeFn.apply(m2 - self.thr)
            m2 = m2 - s2 * self.thr
            mo = self.beta * mo + self.fc3(s2)
            logits = logits + mo
        return logits / self.T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--levels", nargs="+", default=["L1", "L2", "L3"])
    ap.add_argument("--eps", type=float, nargs="+", default=[0.2, 0.4])
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--eot", type=int, default=8)
    ap.add_argument("--restarts", type=int, default=2)
    ap.add_argument("--slopes", type=float, nargs="+", default=[25.0, 5.0, 100.0])
    ap.add_argument("--passes", type=int, default=5)
    ap.add_argument("--snn-epochs", type=int, default=30)
    ap.add_argument("--report3d", default="step3d_report.json")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        a.n, a.steps, a.eot, a.restarts, a.eps, a.levels, a.slopes, a.snn_epochs = 60, 4, 2, 2, [0.4], ["L2"], [25.0], 2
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
    Xte = torch.tensor(enc.transform(test_df), device=dev)
    seed = a.seed
    rng = np.random.default_rng(seed)
    va_mask = np.zeros(len(yall), dtype=bool)             # same cut as steps 3, 3d and 4g
    for c in (0, 1):
        idx = np.where(yall == c)[0]
        va_mask[rng.choice(idx, size=int(0.2 * len(idx)), replace=False)] = True
    Xtr = torch.tensor(Xall[~va_mask], device=dev)
    ytr = torch.tensor(yall[~va_mask], device=dev)
    Xva = torch.tensor(Xall[va_mask], device=dev)
    yva = torch.tensor(yall[va_mask], device=dev)

    h = rep["seeds"][str(seed)]["B"]["snn"]["hidden"]
    ref = SNNVar(enc.dim, h, T=T, det_input=False).to(dev)
    ref.load_state_dict(torch.load("models/B_snn_seed%d.pt" % seed, map_location=dev))
    models = {"SNN full": ("snn", ref, False)}
    variants = [("SNN no-random", T, True), ("SNN one-step", 1, True), ("SNN rand 1st", 1, False)]
    for name, Tv, det in variants:
        torch.manual_seed(seed)
        m = SNNVar(enc.dim, h, T=Tv, det_input=det).to(dev)
        t0 = time.time()
        va = train(m, Xtr, ytr, Xva, yva, a.snn_epochs, st["lr"], st["batch"],
                   log=lambda e, E, l, v, n=name: print("    %s epoch %d/%d  val %.4f" % (n, e, E, v), flush=True))
        models[name] = ("snn", m, det)
        print("  trained %s: val %.4f  [%.0f s]" % (name, va, time.time() - t0), flush=True)
    torch.manual_seed(seed)
    mlp = MLP(enc.dim, h).to(dev)
    va = train(mlp, Xtr, ytr, Xva, yva, 3 if a.smoke else st["mlp_epochs"], st["lr"], st["batch"])
    models["MLP same size"] = ("mlp", mlp, False)
    print("  trained MLP same size (%d units): val %.4f" % (h, va), flush=True)
    for name, (kind, m, det) in models.items():
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)

    def pas(kind, det):
        return a.passes if (kind == "snn" and not det) else 1

    info = []
    print("\nCLEAN ACCURACY ON HALF 1 and parameters")
    for name, (kind, m, det) in models.items():
        p = predict(m, Xte, pas(kind, det)).cpu().numpy()
        acc = float((p == yte)[half1].mean())
        info.append(dict(model=name, half1_acc=acc, params=int(n_params(m))))
        print("  %-14s half1 %.4f   %d parameters" % (name, acc, n_params(m)))

    y = yte.astype(bool)
    pool = np.where((~half1) & y)[0]
    rng2 = np.random.default_rng(seed)
    idx = np.sort(rng2.choice(pool, min(a.n, len(pool)), replace=False))
    df0 = test_df.iloc[idx].reset_index(drop=True)
    X0_np = enc.transform(df0)
    X0 = torch.tensor(X0_np, device=dev)
    caught = {n: predict(m, X0, pas(k, d)).cpu().numpy() == 1 for n, (k, m, d) in models.items()}
    print("\nCaught before the attack: " + "  ".join("%s %.3f" % (n, c.mean()) for n, c in caught.items()))

    def fooled(model, kind, det, Xadv, level):
        x_np = Xadv.cpu().numpy()
        num = enc.inverse_numeric(x_np[:, :len(NUMERIC)])
        moved = np.abs(x_np[:, :len(NUMERIC)] - X0_np[:, :len(NUMERIC)]) > 1e-9
        adv = df0.copy()
        adv[NUMERIC] = np.where(moved, num, df0[NUMERIC].to_numpy(float))
        fin = project(adv, df0, level)
        for c in df0.columns:
            if c not in fin.columns:
                fin[c] = df0[c].to_numpy()
        Xf = torch.tensor(enc.transform(fin), device=dev)
        return predict(model, Xf, pas(kind, det)).cpu().numpy() == 0

    rows = []
    t0 = time.time()
    for level in a.levels:
        cols = [c for c in allowed_to_change(level) if c in NUMERIC]
        mask = torch.zeros(enc.dim, device=dev)
        mask[[NUMERIC.index(c) for c in cols]] = 1.0
        for eps in a.eps:
            line = []
            for name, (kind, m, det) in models.items():
                f = np.zeros(len(df0), bool)
                if kind == "snn":
                    for Xa in pgd(m, X0, mask, eps, 20, 1 if det else 4, "snn", 1, det=det):
                        f |= fooled(m, kind, det, Xa, level)
                    for sl in a.slopes:    # best of several surrogate slopes
                        for Xa in pgd(m, X0, mask, eps, a.steps, 1 if det else a.eot, "snn", a.restarts, slope=sl, det=det):
                            f |= fooled(m, kind, det, Xa, level)
                else:
                    for Xa in pgd(m, X0, mask, eps, a.steps, 1, "mlp", a.restarts):
                        f |= fooled(m, kind, det, Xa, level)
                c = caught[name]
                sr = float((f & c).sum() / max(c.sum(), 1))
                rows.append(dict(seed=seed, level=level, eps=eps, model=name, success=sr, n_caught=int(c.sum())))
                line.append("%s %.2f" % (name, sr))
            print("  %s eps %.1f | %s   [%.0f s]" % (level, eps, " | ".join(line), time.time() - t0), flush=True)
            pd.DataFrame(rows).to_csv("step4h_results.csv", index=False)
    json.dump({"settings": vars(a), "clean": info, "rows": rows}, open("step4h_report.json", "w"))
    print("\nSTEP 4H DONE. Saved step4h_results.csv, step4h_report.json")


if __name__ == "__main__":
    sys.exit(main())
