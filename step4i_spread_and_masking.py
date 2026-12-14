"""
SpikeCheck - Step 4i: two checks on the step 4h result.

PART A - How much do ordinary MLPs differ from each other?
  Step 4h compared the SNN with ONE MLP. But two MLPs of the same size, trained from different
  random starts, can be fooled at quite different rates. Here we train K MLPs (same size as the
  SNN, different starts) and give them all the same strong gradient attack. We also retrain a few
  extra SNNs. If the SNN is outside the spread of the MLPs, its advantage is real;
  if it sits inside the spread, it could be luck of the training.

PART B - Is the "random spikes, one step" network really strong, or does the gradient lie?
  That network looked very hard to fool in step 4h but it is a bit less accurate and very noisy.
  We attack three detectors twice: with the gradient attack (as in 4h) and with the question-only
  attack of step 4d (no gradient used). If the question-only attack fools the network MUCH more
  than the gradient attack, the gradient was lying (gradient masking).

HOW TO RUN (folder results, after step 4h), one line at a time:
      python ..\\step4i_spread_and_masking.py --seed 0
  Quick check:  python ..\\step4i_spread_and_masking.py --smoke
  Saves: step4i_results.csv, step4i_report.json (overwritten at each seed: copy the screen output)
"""
import argparse
import json
import sys
import time

import numpy as np
import pandas as pd
import torch

from step2_project_is_valid import allowed_to_change, load_nslkdd, project
from step3_train_models import MLP, NUMERIC, Encoder, find_file, n_params, predict, train
from step4c_snn_strong import pgd
from step4d_gradient_free import random_search
from step4h_mechanism import SNNVar
from testsplit import half_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--k-mlp", type=int, default=5, help="number of MLPs trained from different starts")
    ap.add_argument("--k-snn", type=int, default=2, help="number of EXTRA SNNs trained from different starts")
    ap.add_argument("--levels", nargs="+", default=["L1", "L2", "L3"])
    ap.add_argument("--eps", type=float, nargs="+", default=[0.2, 0.4])
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--eot", type=int, default=8)
    ap.add_argument("--restarts", type=int, default=2)
    ap.add_argument("--slopes", type=float, nargs="+", default=[25.0, 5.0, 100.0])
    ap.add_argument("--queries", type=int, default=500)
    ap.add_argument("--draws", type=int, default=3)
    ap.add_argument("--frac", type=float, default=0.3)
    ap.add_argument("--passes", type=int, default=5)
    ap.add_argument("--snn-epochs", type=int, default=30)
    ap.add_argument("--report3d", default="step3d_report.json")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        a.n, a.steps, a.eot, a.restarts, a.eps, a.levels, a.slopes = 60, 4, 2, 2, [0.4], ["L2"], [25.0]
        a.snn_epochs, a.k_mlp, a.k_snn, a.queries = 2, 2, 1, 10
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
    va_mask = np.zeros(len(yall), dtype=bool)             # same cut as steps 3, 3d, 4g and 4h
    for c in (0, 1):
        idx = np.where(yall == c)[0]
        va_mask[rng.choice(idx, size=int(0.2 * len(idx)), replace=False)] = True
    Xtr = torch.tensor(Xall[~va_mask], device=dev)
    ytr = torch.tensor(yall[~va_mask], device=dev)
    Xva = torch.tensor(Xall[va_mask], device=dev)
    yva = torch.tensor(yall[va_mask], device=dev)
    Xte = torch.tensor(enc.transform(test_df), device=dev)
    h = rep["seeds"][str(seed)]["B"]["snn"]["hidden"]
    mlp_epochs = 3 if a.smoke else st["mlp_epochs"]

    models = {}     # name -> (kind, model, det)
    ref = SNNVar(enc.dim, h, T=T).to(dev)
    ref.load_state_dict(torch.load("models/B_snn_seed%d.pt" % seed, map_location=dev))
    models["SNN full"] = ("snn", ref, False)
    for k in range(a.k_snn):
        torch.manual_seed(5000 + 100 * seed + k)
        m = SNNVar(enc.dim, h, T=T).to(dev)
        t0 = time.time()
        va = train(m, Xtr, ytr, Xva, yva, a.snn_epochs, st["lr"], st["batch"])
        models["SNN extra %d" % (k + 1)] = ("snn", m, False)
        print("  trained SNN extra %d: val %.4f  [%.0f s]" % (k + 1, va, time.time() - t0), flush=True)
    for k in range(a.k_mlp):
        torch.manual_seed(7000 + 100 * seed + k)
        m = MLP(enc.dim, h).to(dev)
        va = train(m, Xtr, ytr, Xva, yva, mlp_epochs, st["lr"], st["batch"])
        models["MLP %d" % (k + 1)] = ("mlp", m, False)
        print("  trained MLP %d (%d units): val %.4f" % (k + 1, h, va), flush=True)
    torch.manual_seed(seed)                               # same recipe as step 4h
    r1 = SNNVar(enc.dim, h, T=1, det_input=False).to(dev)
    va = train(r1, Xtr, ytr, Xva, yva, a.snn_epochs, st["lr"], st["batch"])
    models["SNN rand 1st"] = ("snn", r1, False)
    print("  trained SNN rand 1st: val %.4f" % va, flush=True)
    for name, (kind, m, det) in models.items():
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)

    def pas(kind):
        return a.passes if kind == "snn" else 1

    print("\nCLEAN ACCURACY ON HALF 1")
    for name, (kind, m, det) in models.items():
        p = predict(m, Xte, pas(kind)).cpu().numpy()
        print("  %-14s half1 %.4f" % (name, float((p == yte)[half1].mean())))

    y = yte.astype(bool)
    pool = np.where((~half1) & y)[0]
    rng2 = np.random.default_rng(seed)
    idx = np.sort(rng2.choice(pool, min(a.n, len(pool)), replace=False))
    df0 = test_df.iloc[idx].reset_index(drop=True)
    X0_np = enc.transform(df0)
    X0 = torch.tensor(X0_np, device=dev)
    caught = {n: predict(m, X0, pas(k)).cpu().numpy() == 1 for n, (k, m, d) in models.items()}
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

    gen = torch.Generator(device=dev)
    gen.manual_seed(1000 + seed)
    qonly = ["SNN full", "SNN rand 1st", "MLP 1"]
    rows = []
    t0 = time.time()
    for level in a.levels:
        cols = [c for c in allowed_to_change(level) if c in NUMERIC]
        mask = torch.zeros(enc.dim, device=dev)
        mask[[NUMERIC.index(c) for c in cols]] = 1.0
        for eps in a.eps:
            res = {}
            for name, (kind, m, det) in models.items():
                f = np.zeros(len(df0), bool)
                if kind == "snn":
                    for Xa in pgd(m, X0, mask, eps, 20, 4, "snn", 1):
                        f |= final_check(m, kind, Xa, level)
                    for sl in a.slopes:
                        for Xa in pgd(m, X0, mask, eps, a.steps, a.eot, "snn", a.restarts, slope=sl):
                            f |= final_check(m, kind, Xa, level)
                else:
                    for Xa in pgd(m, X0, mask, eps, a.steps, 1, "mlp", a.restarts):
                        f |= final_check(m, kind, Xa, level)
                c = caught[name]
                res[name] = float((f & c).sum() / max(c.sum(), 1))
                rows.append(dict(seed=seed, part="A_gradient", level=level, eps=eps, model=name,
                                 success=res[name], n_caught=int(c.sum())))
            mlps = [res[n] for n in res if n.startswith("MLP ")]
            snns = [res[n] for n in res if n.startswith("SNN ") and n != "SNN rand 1st"]
            print("  A  %s eps %.1f | SNN full %.2f | SNN all (%d): %s | MLPs (%d): mean %.2f sd %.2f  range %.2f-%.2f   [%.0f s]" % (
                level, eps, res["SNN full"], len(snns), " ".join("%.2f" % v for v in snns), len(mlps),
                np.mean(mlps), np.std(mlps), min(mlps), max(mlps), time.time() - t0), flush=True)
            line = []
            for name in qonly:
                kind, m, det = models[name]
                Xa = random_search(m, kind, X0, mask, eps, a.queries, a.draws, a.frac, gen)
                fq = final_check(m, kind, Xa, level)
                c = caught[name]
                sq = float((fq & c).sum() / max(c.sum(), 1))
                rows.append(dict(seed=seed, part="B_question_only", level=level, eps=eps, model=name,
                                 success=sq, n_caught=int(c.sum())))
                line.append("%s: gradient %.2f / question-only %.2f" % (name, res[name], sq))
            print("  B  %s eps %.1f | %s   [%.0f s]" % (level, eps, " | ".join(line), time.time() - t0), flush=True)
            pd.DataFrame(rows).to_csv("step4i_results.csv", index=False)
    json.dump({"settings": vars(a), "rows": rows}, open("step4i_report.json", "w"))
    print("\nSTEP 4I DONE. Saved step4i_results.csv, step4i_report.json")


if __name__ == "__main__":
    sys.exit(main())
