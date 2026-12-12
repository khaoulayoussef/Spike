"""
SpikeCheck - Step 4c: is the SNN really harder to fool, or was our attack on it too weak?

WHAT THIS DOES (in plain words)
  In step 4 the SNN was fooled less often than the MLP. That can mean two things:
    (a) the SNN really resists better, or
    (b) our attack on the SNN was weaker (the SNN has random spikes and a step-shaped neuron,
        which make gradients unreliable: "gradient masking").
  To tell them apart we give the trickster MORE EFFORT against the SNN and compare with
  the MLP given the SAME effort:
    - more steps, several random starts, many random draws of the spikes (EOT);
    - different "slopes" for the surrogate gradient (the shape used to pretend the neuron
      has a slope);
    - a version with no randomness in the input (expected spike rates);
    - a record counts as fooled if ANY of these attacks fools it ("best of all").
  Everything is repaired by project() before the detector is asked. We also measure the
  SMALLEST budget (eps) at which each record is fooled, on a grid of budgets.
  If the SNN still resists when the effort is high, (a) is more credible. If the gap
  with the MLP shrinks a lot, it was (b).

HOW TO RUN (in the 'results' folder, after steps 3d and 4):
      python ..\\step4c_snn_strong.py --n 600 --seeds 0 --settings B
  Quick check:  python ..\\step4c_snn_strong.py --smoke
  Saves: step4c_results.csv, step4c_mineps.csv, step4c_report.json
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
from step3_train_models import MLP, NUMERIC, SNN, Encoder, SpikeFn, find_file, predict
from testsplit import half_split


def snn_logits(model, x, det=False):
    """SNN forward with gradient through the random input spikes (straight-through).
    det=True: no randomness, the input spike is its expected value x."""
    B = x.shape[0]
    m1 = torch.zeros(B, model.fc1.out_features, device=x.device)
    m2 = torch.zeros(B, model.fc2.out_features, device=x.device)
    mo = torch.zeros(B, 2, device=x.device)
    logits = torch.zeros(B, 2, device=x.device)
    for _ in range(model.T):
        s0 = x if det else x + (torch.bernoulli(x.detach()) - x).detach()
        m1 = model.beta * m1 + model.fc1(s0)
        s1 = SpikeFn.apply(m1 - model.thr)
        m1 = m1 - s1 * model.thr
        m2 = model.beta * m2 + model.fc2(s1)
        s2 = SpikeFn.apply(m2 - model.thr)
        m2 = m2 - s2 * model.thr
        mo = model.beta * mo + model.fc3(s2)
        logits = logits + mo
    return logits / model.T


def pgd(model, X0, mask, eps, steps, eot, kind, restarts, slope=25.0, det=False, batch=1024):
    """Returns a list (one per random start) of attacked records, encoded 0..1."""
    SpikeFn.SLOPE = slope
    outs = [[] for _ in range(restarts)]
    alpha = 2.5 * eps / steps
    for i in range(0, len(X0), batch):
        xb0 = X0[i:i + batch]
        target = torch.zeros(len(xb0), dtype=torch.long, device=xb0.device)
        for r in range(restarts):
            x = xb0.clone()
            if r > 0:   # random start inside the box (the first start is the record itself)
                x = (x + (torch.rand_like(x) * 2 - 1) * eps * mask).clamp(0, 1)
            for _ in range(steps):
                x.requires_grad_(True)
                loss = 0
                for _e in range(eot if kind == "snn" else 1):
                    lg = snn_logits(model, x, det) if kind == "snn" else model(x)
                    loss = loss + F.cross_entropy(lg, target, reduction="sum")
                g, = torch.autograd.grad(loss, x)
                x = x.detach() - alpha * g.sign() * mask
                x = torch.min(torch.max(x, xb0 - eps), xb0 + eps).clamp(0, 1)
            outs[r].append(x.detach())
    SpikeFn.SLOPE = 25.0
    return [torch.cat(o) for o in outs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--settings", nargs="+", default=["B"])
    ap.add_argument("--levels", nargs="+", default=["L1", "L2", "L3"])
    ap.add_argument("--eps", type=float, nargs="+", default=[0.05, 0.1, 0.2, 0.3, 0.4, 0.6])
    ap.add_argument("--n", type=int, default=600, help="attack records per seed")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--eot", type=int, default=8)
    ap.add_argument("--restarts", type=int, default=2)
    ap.add_argument("--slopes", type=float, nargs="+", default=[5.0, 100.0])
    ap.add_argument("--passes", type=int, default=5)
    ap.add_argument("--report3d", default="step3d_report.json")
    ap.add_argument("--out", default="step4c", help="prefix of the output files")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        a.n, a.steps, a.eot, a.restarts, a.eps, a.levels, a.slopes = 60, 4, 2, 2, [0.2, 0.4], ["L2"], [5.0]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", dev)
    rep = json.load(open(a.report3d))
    T = rep["settings"]["T"]
    train_df = load_nslkdd(find_file("KDDTrain+.txt"))
    test_df = load_nslkdd(find_file("KDDTest+.txt"))
    if a.smoke:
        train_df = train_df.sample(8000, random_state=0).reset_index(drop=True)
        test_df = test_df.sample(3000, random_state=0).reset_index(drop=True)
    enc = Encoder().fit(train_df)
    half1 = half_split(test_df["label"].to_numpy())
    y = (test_df["label"] != "normal").to_numpy()
    pool = np.where((~half1) & y)[0]

    rows, mins = [], []
    t0 = time.time()
    for seed in a.seeds:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(pool, min(a.n, len(pool)), replace=False))
        df0 = test_df.iloc[idx].reset_index(drop=True)
        X0_np = enc.transform(df0)
        X0 = torch.tensor(X0_np, device=dev)
        for setting in a.settings:
            S = rep["seeds"][str(seed)][setting]
            snn = SNN(enc.dim, S["snn"]["hidden"], T=T).to(dev)
            snn.load_state_dict(torch.load("models/%s_snn_seed%d.pt" % (setting, seed), map_location=dev))
            mlp = MLP(enc.dim, S["mlp"]["width"]).to(dev)
            mlp.load_state_dict(torch.load("models/%s_mlp_seed%d.pt" % (setting, seed), map_location=dev))
            for m in (snn, mlp):
                m.eval()
                for p in m.parameters():
                    p.requires_grad_(False)
            caught = {"SNN": predict(snn, X0, a.passes).cpu().numpy() == 1,
                      "MLP": predict(mlp, X0, 1).cpu().numpy() == 1}
            print("\n== seed %d, setting %s: SNN %d units, MLP %d units; caught before attack: SNN %.3f, MLP %.3f ==" % (
                seed, setting, S["snn"]["hidden"], S["mlp"]["width"], caught["SNN"].mean(), caught["MLP"].mean()))

            def fooled(model, kind, Xadv, level):
                x_np = Xadv.cpu().numpy()
                num = enc.inverse_numeric(x_np[:, :len(NUMERIC)])
                moved = np.abs(x_np[:, :len(NUMERIC)] - X0_np[:, :len(NUMERIC)]) > 1e-9
                adv = df0.copy()
                adv[NUMERIC] = np.where(moved, num, df0[NUMERIC].to_numpy(float))
                fin = project(adv, df0, level)
                for c in df0.columns:
                    if c not in fin.columns:
                        fin[c] = df0[c].to_numpy()
                X = torch.tensor(enc.transform(fin), device=dev)
                p = predict(model, X, a.passes if kind == "snn" else 1).cpu().numpy()
                return p == 0

            first_eps = {(lv, d): np.full(len(df0), np.inf) for lv in a.levels for d in ("SNN", "MLP")}
            for level in a.levels:
                cols = [c for c in allowed_to_change(level) if c in NUMERIC]
                mask = torch.zeros(enc.dim, device=dev)
                mask[[NUMERIC.index(c) for c in cols]] = 1.0
                for eps in a.eps:
                    res = {}
                    # SNN attacks
                    variants = [("base (20 steps, 4 draws)", dict(steps=20, eot=4, restarts=1, slope=25.0, det=False)),
                                ("strong (%d steps, %d draws, %d starts)" % (a.steps, a.eot, a.restarts),
                                 dict(steps=a.steps, eot=a.eot, restarts=a.restarts, slope=25.0, det=False)),
                                ("no randomness in input", dict(steps=a.steps, eot=1, restarts=1, slope=25.0, det=True))]
                    for sl in a.slopes:
                        variants.append(("slope %g" % sl, dict(steps=a.steps, eot=a.eot, restarts=1, slope=sl, det=False)))
                    union = np.zeros(len(df0), bool)
                    for name, kw in variants:
                        f = np.zeros(len(df0), bool)
                        for Xa in pgd(snn, X0, mask, eps, kind="snn", **kw):
                            f |= fooled(snn, "snn", Xa, level)
                        res[name] = f
                        if not name.startswith("base"):
                            union |= f & caught["SNN"]
                    # the base attack also counts in the union
                    union |= res[variants[0][0]] & caught["SNN"]
                    c = caught["SNN"]
                    for name, f in res.items():
                        rows.append(dict(seed=seed, setting=setting, level=level, eps=eps, detector="SNN",
                                         attack=name, success=float((f & c).sum() / max(c.sum(), 1))))
                    rows.append(dict(seed=seed, setting=setting, level=level, eps=eps, detector="SNN",
                                     attack="best of all", success=float(union.sum() / max(c.sum(), 1))))
                    # MLP with the same effort
                    fm = np.zeros(len(df0), bool)
                    for Xa in pgd(mlp, X0, mask, eps, a.steps, 1, "mlp", a.restarts):
                        fm |= fooled(mlp, "mlp", Xa, level)
                    cm = caught["MLP"]
                    mlp_s = float((fm & cm).sum() / max(cm.sum(), 1))
                    rows.append(dict(seed=seed, setting=setting, level=level, eps=eps, detector="MLP",
                                     attack="same effort (%d steps, %d starts)" % (a.steps, a.restarts), success=mlp_s))
                    # smallest eps seen so far (grid in increasing order)
                    for d, fl, cc in (("SNN", union, caught["SNN"]), ("MLP", fm, caught["MLP"])):
                        new = fl & cc & np.isinf(first_eps[(level, d)])
                        first_eps[(level, d)][new] = eps
                    print("  %s eps %.2f: SNN base %.2f -> best of all %.2f | MLP same effort %.2f   [%.0f s]" % (
                        level, eps, res[variants[0][0]][c].mean() if c.any() else float('nan'),
                        union.sum() / max(c.sum(), 1), mlp_s, time.time() - t0), flush=True)
                for d in ("SNN", "MLP"):
                    fe = first_eps[(level, d)][caught[d]]
                    mins.append(dict(seed=seed, setting=setting, level=level, detector=d,
                                     median_min_eps=float(np.median(fe[np.isfinite(fe)])) if np.isfinite(fe).any() else float("nan"),
                                     share_never_fooled=float(np.isinf(fe).mean()), grid_max=max(a.eps)))
                pd.DataFrame(rows).to_csv(a.out + "_results.csv", index=False)
                pd.DataFrame(mins).to_csv(a.out + "_mineps.csv", index=False)

    mm = pd.DataFrame(mins)
    print("\nSMALLEST BUDGET THAT FOOLS A RECORD (median over fooled records) and share never fooled up to eps %.1f" % max(a.eps))
    print(mm.to_string(index=False))
    json.dump({"settings": vars(a), "rows": rows, "mineps": mins}, open(a.out + "_report.json", "w"))
    print("\nSTEP 4C DONE. Saved %s_results.csv, %s_mineps.csv, %s_report.json" % (a.out, a.out, a.out))


if __name__ == "__main__":
    sys.exit(main())
