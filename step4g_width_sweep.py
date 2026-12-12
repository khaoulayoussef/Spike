"""
SpikeCheck - Step 4g: is the SNN harder to fool, or was the MLP simply too small?

WHAT THIS DOES (in plain words)
  In the control of step 4c (setting A) the MLP had only 4 units; a network that small may be
  brittle. Here we keep the SNN of setting B (128 units) and attack it next to MLPs of
  4, 16, 64 and 256 units, trained on the same data. Every MLP gets the same strong attack
  (50 steps, 2 random starts). The SNN gets the best of two attacks (the ordinary one and the
  strong one with 8 random draws). Everything is repaired by project().
  If the SNN stays harder to fool than the BIG MLPs, the advantage is not about size.
  If the gap vanishes for big MLPs, size explains it.

HOW TO RUN (folder results, after steps 3d and 4c):
      python ..\\step4g_width_sweep.py
  Quick check:  python ..\\step4g_width_sweep.py --smoke
  Saves: step4g_results.csv, step4g_report.json
"""
import argparse
import json
import sys
import time

import numpy as np
import pandas as pd
import torch

from step2_project_is_valid import allowed_to_change, load_nslkdd, project
from step3_train_models import MLP, NUMERIC, SNN, Encoder, find_file, n_params, predict, train
from step4c_snn_strong import pgd
from testsplit import half_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--widths", type=int, nargs="+", default=[4, 16, 64, 256])
    ap.add_argument("--levels", nargs="+", default=["L1", "L2", "L3"])
    ap.add_argument("--eps", type=float, nargs="+", default=[0.2, 0.4])
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--eot", type=int, default=8)
    ap.add_argument("--restarts", type=int, default=2)
    ap.add_argument("--passes", type=int, default=5)
    ap.add_argument("--report3d", default="step3d_report.json")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        a.n, a.steps, a.eot, a.restarts, a.eps, a.levels, a.widths = 60, 4, 2, 2, [0.4], ["L2"], [4, 16]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", dev)
    rep = json.load(open(a.report3d))
    st = rep["settings"]
    T = st["T"]
    epochs = 3 if a.smoke else st["mlp_epochs"]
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
    va_mask = np.zeros(len(yall), dtype=bool)             # same cut as steps 3 and 3d
    for c in (0, 1):
        idx = np.where(yall == c)[0]
        va_mask[rng.choice(idx, size=int(0.2 * len(idx)), replace=False)] = True
    Xtr = torch.tensor(Xall[~va_mask], device=dev)
    ytr = torch.tensor(yall[~va_mask], device=dev)
    Xva = torch.tensor(Xall[va_mask], device=dev)
    yva = torch.tensor(yall[va_mask], device=dev)

    S = rep["seeds"][str(seed)]["B"]
    snn = SNN(enc.dim, S["snn"]["hidden"], T=T).to(dev)
    snn.load_state_dict(torch.load("models/B_snn_seed%d.pt" % seed, map_location=dev))
    models = {"SNN %d units" % S["snn"]["hidden"]: ("snn", snn)}
    for w in a.widths:
        torch.manual_seed(seed)
        m = MLP(enc.dim, w).to(dev)
        va = train(m, Xtr, ytr, Xva, yva, epochs, st["lr"], st["batch"])
        models["MLP %d units" % w] = ("mlp", m)
        print("  trained MLP %d units: val %.4f" % (w, va), flush=True)
    for name, (kind, m) in models.items():
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)
    info = []
    print("\nCLEAN ACCURACY ON HALF 1 (pairing half) and parameters")
    for name, (kind, m) in models.items():
        p = predict(m, Xte, a.passes if kind == "snn" else 1).cpu().numpy()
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
    caught = {n: predict(m, X0, a.passes if k == "snn" else 1).cpu().numpy() == 1 for n, (k, m) in models.items()}
    print("\nCaught before the attack: " + "  ".join("%s %.3f" % (n, c.mean()) for n, c in caught.items()))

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
        Xf = torch.tensor(enc.transform(fin), device=dev)
        return predict(model, Xf, a.passes if kind == "snn" else 1).cpu().numpy() == 0

    rows = []
    t0 = time.time()
    for level in a.levels:
        cols = [c for c in allowed_to_change(level) if c in NUMERIC]
        mask = torch.zeros(enc.dim, device=dev)
        mask[[NUMERIC.index(c) for c in cols]] = 1.0
        for eps in a.eps:
            line = []
            for name, (kind, m) in models.items():
                f = np.zeros(len(df0), bool)
                if kind == "snn":
                    for Xa in pgd(m, X0, mask, eps, 20, 4, "snn", 1):
                        f |= fooled(m, kind, Xa, level)
                    for Xa in pgd(m, X0, mask, eps, a.steps, a.eot, "snn", a.restarts):
                        f |= fooled(m, kind, Xa, level)
                else:
                    for Xa in pgd(m, X0, mask, eps, a.steps, 1, "mlp", a.restarts):
                        f |= fooled(m, kind, Xa, level)
                c = caught[name]
                sr = float((f & c).sum() / max(c.sum(), 1))
                rows.append(dict(seed=seed, level=level, eps=eps, model=name, success=sr, n_caught=int(c.sum())))
                line.append("%s %.2f" % (name, sr))
            print("  %s eps %.1f | %s   [%.0f s]" % (level, eps, " | ".join(line), time.time() - t0), flush=True)
            pd.DataFrame(rows).to_csv("step4g_results.csv", index=False)
    json.dump({"settings": vars(a), "clean": info, "rows": rows}, open("step4g_report.json", "w"))
    print("\nSTEP 4G DONE. Saved step4g_results.csv, step4g_report.json")


if __name__ == "__main__":
    sys.exit(main())
