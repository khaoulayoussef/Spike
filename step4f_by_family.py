"""
SpikeCheck - Step 4f: who is easy to fool, by ATTACK FAMILY (DoS, Probe, R2L, U2R)?

WHAT THIS DOES (in plain words)
  Until now all attack records were mixed. Here we split them by family and ask, for each
  family: how often is it caught before the attack, and how often does a disguised record
  now pass as normal? Detectors: SNN, MLP (gradient attack, 20 steps; the SNN with 4 random
  draws), and the random forest (it receives the disguises crafted on the MLP, as in step 4).
  UCS is not here (it answers too slowly for thousands of records; see step 4e for UCS).
  Every disguise is repaired by project() before the detector is asked.

HOW TO RUN (folder results, after step 3d):
      python ..\\step4f_by_family.py
  Quick check:  python ..\\step4f_by_family.py --smoke
  Saves: step4f_results.csv, step4f_report.json
"""
import argparse
import json
import sys
import time

import joblib
import numpy as np
import pandas as pd
import torch

from step1_data_checks import family
from step2_project_is_valid import allowed_to_change, load_nslkdd, project
from step3_train_models import MLP, NUMERIC, SNN, Encoder, find_file, predict
from step4c_snn_strong import pgd
from testsplit import half_split

FAMS = ("DoS", "Probe", "R2L", "U2R")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--setting", default="B")
    ap.add_argument("--levels", nargs="+", default=["L1", "L2", "L3"])
    ap.add_argument("--eps", type=float, nargs="+", default=[0.2, 0.4])
    ap.add_argument("--per-family", type=int, default=400)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--eot", type=int, default=4)
    ap.add_argument("--passes", type=int, default=5)
    ap.add_argument("--report3d", default="step3d_report.json")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        a.per_family, a.steps, a.eot, a.eps, a.levels, a.seeds = 30, 3, 2, [0.4], ["L2"], [0]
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
    fam_all = np.array([family(l) for l in test_df["label"]])
    rows = []
    t0 = time.time()
    for seed in a.seeds:
        rng = np.random.default_rng(seed)
        idx = []
        for f in FAMS:
            pool = np.where((~half1) & (fam_all == f))[0]
            idx.append(rng.choice(pool, min(a.per_family, len(pool)), replace=False))
        idx = np.sort(np.concatenate(idx))
        df0 = test_df.iloc[idx].reset_index(drop=True)
        fam0 = fam_all[idx]
        X0_np = enc.transform(df0)
        X0 = torch.tensor(X0_np, device=dev)
        S = rep["seeds"][str(seed)][a.setting]
        snn = SNN(enc.dim, S["snn"]["hidden"], T=T).to(dev)
        snn.load_state_dict(torch.load("models/%s_snn_seed%d.pt" % (a.setting, seed), map_location=dev))
        mlp = MLP(enc.dim, S["mlp"]["width"]).to(dev)
        mlp.load_state_dict(torch.load("models/%s_mlp_seed%d.pt" % (a.setting, seed), map_location=dev))
        rf = joblib.load("models/rf_seed%d.joblib" % seed)
        for m in (snn, mlp):
            m.eval()
            for p in m.parameters():
                p.requires_grad_(False)
        caught = {"SNN": predict(snn, X0, a.passes).cpu().numpy() == 1,
                  "MLP": predict(mlp, X0, 1).cpu().numpy() == 1,
                  "RF": rf.predict(X0_np).astype(int) == 1}
        print("\n== seed %d: %d attack records (%s) ==" % (seed, len(df0), ", ".join("%s %d" % (f, (fam0 == f).sum()) for f in FAMS)))
        for f in FAMS:
            m_ = fam0 == f
            print("  caught before the attack, %-5s: " % f + "  ".join("%s %.2f" % (d, caught[d][m_].mean()) for d in caught))
            for d in caught:
                rows.append(dict(seed=seed, family=f, level="-", eps=0.0, detector=d, kind="caught_before",
                                 n=int(m_.sum()), n_caught=int(caught[d][m_].sum()), rate=float(caught[d][m_].mean())))

        def passes_normal(model, kind, Xadv, level):
            x_np = Xadv.cpu().numpy() if torch.is_tensor(Xadv) else Xadv
            num = enc.inverse_numeric(x_np[:, :len(NUMERIC)])
            moved = np.abs(x_np[:, :len(NUMERIC)] - X0_np[:, :len(NUMERIC)]) > 1e-9
            adv = df0.copy()
            adv[NUMERIC] = np.where(moved, num, df0[NUMERIC].to_numpy(float))
            fin = project(adv, df0, level)
            for c in df0.columns:
                if c not in fin.columns:
                    fin[c] = df0[c].to_numpy()
            Xf = enc.transform(fin)
            if kind == "rf":
                return model.predict(Xf).astype(int) == 0
            return predict(model, torch.tensor(Xf, device=dev), a.passes if kind == "snn" else 1).cpu().numpy() == 0

        for level in a.levels:
            cols = [c for c in allowed_to_change(level) if c in NUMERIC]
            mask = torch.zeros(enc.dim, device=dev)
            mask[[NUMERIC.index(c) for c in cols]] = 1.0
            for eps in a.eps:
                Xs = pgd(snn, X0, mask, eps, a.steps, a.eot, "snn", 1)[0]
                Xm = pgd(mlp, X0, mask, eps, a.steps, 1, "mlp", 1)[0]
                res = {"SNN": passes_normal(snn, "snn", Xs, level),
                       "MLP": passes_normal(mlp, "mlp", Xm, level),
                       "RF": passes_normal(rf, "rf", Xm.cpu().numpy(), level)}
                line = []
                for f in FAMS:
                    m_ = fam0 == f
                    cell = []
                    for d in ("SNN", "MLP", "RF"):
                        c = caught[d] & m_
                        sr = float((res[d] & c).sum() / max(c.sum(), 1))
                        rows.append(dict(seed=seed, family=f, level=level, eps=eps, detector=d, kind="success",
                                         n=int(m_.sum()), n_caught=int(c.sum()), rate=sr))
                        cell.append("%s %.2f" % (d, sr))
                    line.append("%s: %s" % (f, " ".join(cell)))
                print("  %s eps %.1f | %s   [%.0f s]" % (level, eps, " | ".join(line), time.time() - t0), flush=True)
                pd.DataFrame(rows).to_csv("step4f_results.csv", index=False)
    df = pd.DataFrame(rows)
    print("\nCAUGHT BEFORE THE ATTACK, mean over seeds")
    print(df[df.kind == "caught_before"].groupby(["family", "detector"])["rate"].mean().unstack().round(3).to_string())
    print("\nSUCCESS OF THE DISGUISE (share of caught records now passing as normal), weighted by caught records, all seeds")
    sdf = df[df.kind == "success"].copy()
    sdf["k"] = sdf["rate"] * sdf["n_caught"]
    g = sdf.groupby(["level", "eps", "family", "detector"]).agg(k=("k", "sum"), nc=("n_caught", "sum"))
    g["rate"] = (g["k"] / g["nc"].clip(lower=1)).round(3)
    print(g["rate"].unstack("detector").to_string())
    json.dump({"settings": vars(a), "rows": rows}, open("step4f_report.json", "w"))
    print("\nSTEP 4F DONE. Saved step4f_results.csv, step4f_report.json")


if __name__ == "__main__":
    sys.exit(main())
