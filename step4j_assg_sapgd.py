"""
SpikeCheck - Step 4j: a stronger, more careful attack on the SNN (after Wang et al., CVPR 2026)

WHY (in plain words)
  Wang et al. 2025/2026 say that attacks on spiking networks are often too weak, because the
  neuron is a step and the gradient "vanishes" (is zero almost everywhere), so the robustness of
  SNNs has been OVERESTIMATED. They give two ideas:
    ASSG   : the slope used to pretend the step has a gradient is NOT fixed; it is adapted, for each
             neuron, each time step and each record, from the size of the neuron's voltage |u|
             (alpha = omega / (M + gamma*D), M = moving average of |u|, D = moving deviation).
    SA-PGD : an attack with a momentum (normalised by its L1 size) and a step size that adapts
             to how much the gradient oscillates, clipped to the budget.
  In steps 4c/4h we used fixed slopes (25, 5, 100) and plain PGD. Here we add ASSG + SA-PGD and
  ask: does our SNN still look harder to fool than the same-size MLP?
  We compare, on the SAME records:  (a) our old attack (best of 3 fixed slopes),
  (b) ASSG + SA-PGD (best of a few omega values), (c) the union of both.
  The MLP gets the same new optimiser (SA-PGD, plain gradient), to be fair.
  We also attack the "random spikes, 1 step" network: if its strong resistance falls with the
  new attack, it was gradient masking.

  Simplifications to be honest about (not the exact code of the authors):
    - omega is chosen by trying a few values (A = 0.80, 0.87, 0.93), not by ternary search;
    - SA-PGD step size is halved at 25%, 50%, 75% of the steps (not the exact APGD rule);
    - beta_m = 0.75 and beta_v = 0.99 are our choices; the final iterate is kept.

HOW TO RUN (folder results, after step 4h), one line at a time:
      python ..\\step4j_assg_sapgd.py --seed 0
  Quick check:  python ..\\step4j_assg_sapgd.py --smoke
  Saves: step4j_results.csv, step4j_report.json (overwritten at each seed: copy the screen output)
"""
import argparse
import json
import math
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from step2_project_is_valid import allowed_to_change, load_nslkdd, project
from step3_train_models import MLP, NUMERIC, Encoder, find_file, predict, train
from step4c_snn_strong import pgd
from step4h_mechanism import SNNVar
from testsplit import half_split


class SpikeA(torch.autograd.Function):
    """Step neuron; the backward slope alpha is given per element (ASSG, Atan shape)."""

    @staticmethod
    def forward(ctx, v, alpha):
        ctx.save_for_backward(v, alpha)
        return (v > 0).to(v.dtype)

    @staticmethod
    def backward(ctx, g):
        v, alpha = ctx.saved_tensors
        c = math.pi / 2 * alpha
        return g * (alpha / 2) / (1 + (c * v) ** 2), None


class AssgState:
    """Moving average M and moving deviation D of |u| for every (time step, record, neuron)."""

    def __init__(self, model, B, dev, m0, d0):
        T = model.T
        sh1, sh2 = (T, B, model.fc1.out_features), (T, B, model.fc2.out_features)
        self.M = [torch.full(sh1, m0, device=dev), torch.full(sh2, m0, device=dev)]
        self.D = [torch.full(sh1, d0, device=dev), torch.full(sh2, d0, device=dev)]

    def alpha(self, layer, t, u, omega, b1, b2, gamma):
        with torch.no_grad():
            a = u.detach().abs()
            self.M[layer][t] = b1 * self.M[layer][t] + (1 - b1) * a
            self.D[layer][t] = b2 * self.D[layer][t] + (1 - b2) * (a - self.M[layer][t]).abs()
            return (omega / (self.M[layer][t] + gamma * self.D[layer][t] + 1e-6)).clamp(max=1000.0)


def snn_logits_assg(model, x, st, omega, b1, b2, gamma):
    B = x.shape[0]
    m1 = torch.zeros(B, model.fc1.out_features, device=x.device)
    m2 = torch.zeros(B, model.fc2.out_features, device=x.device)
    mo = torch.zeros(B, 2, device=x.device)
    logits = torch.zeros(B, 2, device=x.device)
    det = getattr(model, "det_input", False)
    for t in range(model.T):
        s0 = x if det else x + (torch.bernoulli(x.detach()) - x).detach()
        m1 = model.beta * m1 + model.fc1(s0)
        u1 = m1 - model.thr
        s1 = SpikeA.apply(u1, st.alpha(0, t, u1, omega, b1, b2, gamma))
        m1 = m1 - s1 * model.thr
        m2 = model.beta * m2 + model.fc2(s1)
        u2 = m2 - model.thr
        s2 = SpikeA.apply(u2, st.alpha(1, t, u2, omega, b1, b2, gamma))
        m2 = m2 - s2 * model.thr
        mo = model.beta * mo + model.fc3(s2)
        logits = logits + mo
    return logits / model.T


def sapgd(fn, reset, X0, mask, eps, steps, eot, restarts, bm=0.75, bv=0.99, xi=1e-8):
    """SA-PGD under the L-infinity budget eps (our encoded 0..1 units) on the allowed columns.
    fn(x) returns logits; reset() restarts any internal state. Returns one attacked set per start."""
    outs = []
    target = torch.zeros(len(X0), dtype=torch.long, device=X0.device)
    for r in range(restarts):
        reset()
        x = X0.clone()
        if r > 0:
            x = (x + (torch.rand_like(x) * 2 - 1) * eps * mask).clamp(0, 1)
        m = torch.zeros_like(x)
        v = torch.zeros_like(x)
        for k in range(steps):
            eta = 2 * eps * (0.5 ** int(4 * k / steps))
            x.requires_grad_(True)
            loss = 0
            for _ in range(eot):
                loss = loss + F.cross_entropy(fn(x), target, reduction="sum")
            g, = torch.autograd.grad(loss, x)
            d = -g * mask                                   # go toward "normal"
            d = d / (d.abs().sum(1, keepdim=True) + 1e-12)  # L1-normalised direction
            m = bm * m + d
            v = bv * v + d * d
            step = torch.clamp(m / (v.sqrt() + xi) * eta, -eta, eta) * mask
            x = x.detach() + step
            x = torch.min(torch.max(x, X0 - eps), X0 + eps).clamp(0, 1)
        outs.append(x.detach())
    return outs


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
    ap.add_argument("--A", type=float, nargs="+", default=[0.80, 0.87, 0.93],
                    help="allowed gradient-vanishing degree; omega = (2/pi)*tan(pi*A/2)")
    ap.add_argument("--beta1", type=float, default=0.9)
    ap.add_argument("--beta2", type=float, default=0.9)
    ap.add_argument("--gamma", type=float, default=1.5)
    ap.add_argument("--m0", type=float, default=0.5)
    ap.add_argument("--d0", type=float, default=0.2)
    ap.add_argument("--passes", type=int, default=5)
    ap.add_argument("--snn-epochs", type=int, default=30)
    ap.add_argument("--report3d", default="step3d_report.json")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        a.n, a.steps, a.eot, a.restarts, a.eps, a.levels, a.slopes, a.A, a.snn_epochs = 60, 4, 2, 2, [0.4], ["L2"], [25.0], [0.87], 2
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
    va_mask = np.zeros(len(yall), dtype=bool)             # same cut as steps 3, 3d, 4g, 4h, 4i
    for c in (0, 1):
        idx = np.where(yall == c)[0]
        va_mask[rng.choice(idx, size=int(0.2 * len(idx)), replace=False)] = True
    Xtr = torch.tensor(Xall[~va_mask], device=dev)
    ytr = torch.tensor(yall[~va_mask], device=dev)
    Xva = torch.tensor(Xall[va_mask], device=dev)
    yva = torch.tensor(yall[va_mask], device=dev)
    h = rep["seeds"][str(seed)]["B"]["snn"]["hidden"]

    models = {}
    ref = SNNVar(enc.dim, h, T=T).to(dev)
    ref.load_state_dict(torch.load("models/B_snn_seed%d.pt" % seed, map_location=dev))
    models["SNN full"] = ("snn", ref)
    torch.manual_seed(seed)                               # same recipe as step 4h
    r1 = SNNVar(enc.dim, h, T=1, det_input=False).to(dev)
    va = train(r1, Xtr, ytr, Xva, yva, a.snn_epochs, st["lr"], st["batch"])
    models["SNN rand 1st"] = ("snn", r1)
    print("  trained SNN rand 1st: val %.4f" % va, flush=True)
    torch.manual_seed(seed)
    mlp = MLP(enc.dim, h).to(dev)
    va = train(mlp, Xtr, ytr, Xva, yva, 3 if a.smoke else st["mlp_epochs"], st["lr"], st["batch"])
    models["MLP same size"] = ("mlp", mlp)
    print("  trained MLP same size (%d units): val %.4f" % (h, va), flush=True)
    for name, (kind, m) in models.items():
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)

    def pas(kind):
        return a.passes if kind == "snn" else 1

    y = yte.astype(bool)
    pool = np.where((~half1) & y)[0]
    rng2 = np.random.default_rng(seed)
    idx = np.sort(rng2.choice(pool, min(a.n, len(pool)), replace=False))
    df0 = test_df.iloc[idx].reset_index(drop=True)
    X0_np = enc.transform(df0)
    X0 = torch.tensor(X0_np, device=dev)
    caught = {n: predict(m, X0, pas(k)).cpu().numpy() == 1 for n, (k, m) in models.items()}
    print("\nCaught before the attack: " + "  ".join("%s %.3f" % (n, c.mean()) for n, c in caught.items()))

    def final_check(model, kind, Xadv, level):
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
        return predict(model, Xf, pas(kind)).cpu().numpy() == 0

    omegas = [(2 / math.pi) * math.tan(math.pi * A / 2) for A in a.A]
    rows = []
    t0 = time.time()
    for level in a.levels:
        cols = [c for c in allowed_to_change(level) if c in NUMERIC]
        mask = torch.zeros(enc.dim, device=dev)
        mask[[NUMERIC.index(c) for c in cols]] = 1.0
        for eps in a.eps:
            res = {}
            for name, (kind, m) in models.items():
                c = caught[name]
                if kind == "snn":
                    f_old = np.zeros(len(df0), bool)
                    for Xa in pgd(m, X0, mask, eps, 20, 4, "snn", 1):
                        f_old |= final_check(m, kind, Xa, level)
                    for sl in a.slopes:
                        for Xa in pgd(m, X0, mask, eps, a.steps, a.eot, "snn", a.restarts, slope=sl):
                            f_old |= final_check(m, kind, Xa, level)
                    f_new = np.zeros(len(df0), bool)
                    for om in omegas:
                        stt = {}

                        def reset(stt=stt, m=m):
                            stt["s"] = AssgState(m, len(X0), dev, a.m0, a.d0)

                        def fn(x, stt=stt, m=m, om=om):
                            return snn_logits_assg(m, x, stt["s"], om, a.beta1, a.beta2, a.gamma)

                        for Xa in sapgd(fn, reset, X0, mask, eps, a.steps, a.eot, a.restarts):
                            f_new |= final_check(m, kind, Xa, level)
                else:
                    f_old = np.zeros(len(df0), bool)
                    for Xa in pgd(m, X0, mask, eps, a.steps, 1, "mlp", a.restarts):
                        f_old |= final_check(m, kind, Xa, level)
                    f_new = np.zeros(len(df0), bool)
                    for Xa in sapgd(m, lambda: None, X0, mask, eps, a.steps, 1, a.restarts):
                        f_new |= final_check(m, kind, Xa, level)
                sc = lambda f: float((f & c).sum() / max(c.sum(), 1))
                res[name] = (sc(f_old), sc(f_new), sc(f_old | f_new))
                for tag, val in zip(("old_pgd", "new_assg_sapgd" if kind == "snn" else "new_sapgd", "union"), res[name]):
                    rows.append(dict(seed=seed, level=level, eps=eps, model=name, attack=tag, success=val,
                                     n_caught=int(c.sum())))
            line = " | ".join("%s old %.2f new %.2f union %.2f" % ((n,) + v) for n, v in res.items())
            print("  %s eps %.1f | %s   [%.0f s]" % (level, eps, line, time.time() - t0), flush=True)
            pd.DataFrame(rows).to_csv("step4j_results.csv", index=False)
    json.dump({"settings": vars(a), "rows": rows}, open("step4j_report.json", "w"))
    print("\nSTEP 4J DONE. Saved step4j_results.csv, step4j_report.json")


if __name__ == "__main__":
    sys.exit(main())
