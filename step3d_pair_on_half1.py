"""
SpikeCheck - Step 3d: pair the models on HALF 1 of KDDTest+ (the attacks use half 2).

WHAT THIS DOES (in plain words)
  Until now the sizes of the MLP and of the small SNN were chosen by looking at the
  whole test file. The attacks of step 4 will use only half 2 of KDDTest+, so the models
  must be chosen on half 1 (see testsplit.py). This program does it again, and saves
  every model that step 4 needs:
    Comparison B (main):  the SNN of step 3 (128 units, 30 passes) and the MLP whose
                          accuracy on half 1 is the closest to the SNN's.
    Comparison A (control): the SNN (12..32 units, 3 passes) and the MLP (2..64 units)
                          whose accuracy on half 1 is the closest to the UCS accuracy
                          on half 1 (read from step3b_report.json).
    A random forest (200 trees), kept as it comes.
  If models/snn_seedN.pt (the SNN of step 3) already exists in the current folder, it is
  loaded instead of being trained again (it was trained on the same 80% of KDDTrain+).

HOW TO RUN (after step 3 and step 3b, in the 'results' folder)
      python ..\\step3d_pair_on_half1.py
  Quick check:  python ..\\step3d_pair_on_half1.py --smoke
  Saves: step3d_report.json and models/B_snn_seedN.pt, B_mlp_seedN.pt, A_snn_seedN.pt,
         A_mlp_seedN.pt, rf_seedN.joblib
"""
import argparse
import json
import os
import shutil
import sys
import time

import numpy as np
import torch

from step2_project_is_valid import load_nslkdd
from step3_train_models import Encoder, MLP, SNN, find_file, n_params, predict, train
from testsplit import half_split


def accs(pred, y, half1):
    ok = pred == y
    return {"full": float(ok.mean()), "half1": float(ok[half1].mean()), "half2": float(ok[~half1].mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--snn-b-hidden", type=int, default=128)
    ap.add_argument("--snn-b-epochs", type=int, default=30)
    ap.add_argument("--mlp-widths-b", type=int, nargs="+", default=[4, 8, 16, 32, 64, 128, 256])
    ap.add_argument("--snn-widths-a", type=int, nargs="+", default=[12, 16, 24, 32])
    ap.add_argument("--snn-epochs-a", type=int, default=3)
    ap.add_argument("--mlp-widths-a", type=int, nargs="+", default=[2, 4, 8, 16, 32, 64])
    ap.add_argument("--mlp-epochs", type=int, default=30)
    ap.add_argument("--T", type=int, default=20)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--passes", type=int, default=5)
    ap.add_argument("--trees", type=int, default=200)
    ap.add_argument("--ucs-report", default="step3b_report.json")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        a.seeds, a.snn_b_hidden, a.snn_b_epochs, a.mlp_widths_b = [0], 16, 2, [4, 8]
        a.snn_widths_a, a.snn_epochs_a, a.mlp_widths_a, a.mlp_epochs, a.T, a.trees = [8, 16], 2, [4, 8], 3, 10, 30

    import joblib
    from sklearn.ensemble import RandomForestClassifier

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", dev, torch.cuda.get_device_name(0) if dev.type == "cuda" else "")
    train_df = load_nslkdd(find_file("KDDTrain+.txt"))
    test_df = load_nslkdd(find_file("KDDTest+.txt"))
    if a.smoke:
        train_df = train_df.sample(8000, random_state=0).reset_index(drop=True)
        test_df = test_df.sample(3000, random_state=0).reset_index(drop=True)
    enc = Encoder().fit(train_df)
    Xall = enc.transform(train_df)
    yall = (train_df["label"] != "normal").to_numpy().astype(np.int64)
    Xte_np = enc.transform(test_df)
    yte_np = (test_df["label"] != "normal").to_numpy().astype(np.int64)
    half1 = half_split(test_df["label"].to_numpy())
    print("Half 1: %d records (pairing)   half 2: %d records (attacks)" % (half1.sum(), (~half1).sum()))
    Xte = torch.tensor(Xte_np, device=dev)

    ucs = {}
    if os.path.exists(a.ucs_report):
        ucs = json.load(open(a.ucs_report))["seeds"]
    else:
        print("WARNING: %s not found: comparison A uses 0.77 as target. Run step 3b first." % a.ucs_report)

    # UCS saved before the split existed: compute its half accuracies from the saved rules (no retraining)
    from step3b_train_ucs import ucs_features
    for sd in a.seeds:
        u = ucs.get(str(sd))
        pk = "models/ucs_seed%d.pkl" % sd
        if u is not None and "half1_acc" not in u and os.path.exists(pk) and not a.smoke:
            import pickle
            pr = np.asarray(pickle.load(open(pk, "rb")).predict(ucs_features(test_df, train_df))).astype(int)
            u.update({"half1_acc": float((pr == yte_np)[half1].mean()), "half2_acc": float((pr == yte_np)[~half1].mean())})
            print("UCS seed %d: half1 %.4f half2 %.4f (from saved rules)" % (sd, u["half1_acc"], u["half2_acc"]))
    os.makedirs("models", exist_ok=True)
    report = {"settings": vars(a), "device": str(dev), "split": {"half1": int(half1.sum()), "half2": int((~half1).sum())},
              "seeds": {}}

    def acc_model(model, passes):
        return accs(predict(model, Xte, passes).cpu().numpy(), yte_np, half1)

    def pick(grid, target):
        ok = [g for g in grid if g[0]["val_acc"] >= 0.9]      # a model that did not learn is never kept
        return min(ok or grid, key=lambda g: abs(g[0]["half1"] - target))

    def run_mlps(widths, seed, Xtr, ytr, Xva, yva, target, tag):
        grid = []
        for w in widths:
            torch.manual_seed(seed)
            m = MLP(enc.dim, w).to(dev)
            va = train(m, Xtr, ytr, Xva, yva, a.mlp_epochs, a.lr, a.batch)
            d = {"width": w, "val_acc": va, "params": n_params(m)}
            d.update(acc_model(m, 1))
            d["gap_half1"] = d["half1"] - target
            grid.append((d, m))
            print("  %s MLP width %3d  val %.4f  half1 %.4f  gap %+.4f  (half2 %.4f)" % (
                tag, w, va, d["half1"], d["gap_half1"], d["half2"]))
        return grid

    for seed in a.seeds:
        print("\n===== seed %d =====" % seed)
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        va_mask = np.zeros(len(yall), dtype=bool)          # same cut as step 3
        for c in (0, 1):
            idx = np.where(yall == c)[0]
            va_mask[rng.choice(idx, size=int(0.2 * len(idx)), replace=False)] = True
        Xtr_np, ytr_np = Xall[~va_mask], yall[~va_mask]
        Xtr = torch.tensor(Xtr_np, device=dev)
        ytr = torch.tensor(ytr_np, device=dev)
        Xva = torch.tensor(Xall[va_mask], device=dev)
        yva = torch.tensor(yall[va_mask], device=dev)
        S = {}

        # ---- B: the SNN of step 3
        t0 = time.time()
        snn_b = SNN(enc.dim, a.snn_b_hidden, T=a.T).to(dev)
        src = "models/snn_seed%d.pt" % seed
        if os.path.exists(src) and not a.smoke:
            snn_b.load_state_dict(torch.load(src, map_location=dev))
            va = float((predict(snn_b, Xva, 1) == yva).float().mean())
            how = "loaded from " + src
        else:
            va = train(snn_b, Xtr, ytr, Xva, yva, a.snn_b_epochs, a.lr, a.batch,
                       log=lambda e, E, l, v: print("    SNN-B epoch %d/%d  val %.4f" % (e, E, v), flush=True))
            how = "trained"
        d_b = {"hidden": a.snn_b_hidden, "val_acc": va, "params": n_params(snn_b), "how": how,
               "seconds": round(time.time() - t0, 1)}
        d_b.update(acc_model(snn_b, a.passes))
        torch.save(snn_b.state_dict(), "models/B_snn_seed%d.pt" % seed)
        print("  B SNN (%s): val %.4f  half1 %.4f  half2 %.4f" % (how, va, d_b["half1"], d_b["half2"]))

        # ---- B: MLP closest to the SNN on half 1
        grid = run_mlps(a.mlp_widths_b, seed, Xtr, ytr, Xva, yva, d_b["half1"], "B")
        best, bm = pick(grid, d_b["half1"])
        torch.save(bm.state_dict(), "models/B_mlp_seed%d.pt" % seed)
        S["B"] = {"snn": d_b, "mlp": best, "mlp_within_1_point": bool(abs(best["gap_half1"]) <= 0.01),
                  "mlp_grid": [g[0] for g in grid]}

        # ---- A: models near the UCS accuracy on half 1
        u = ucs.get(str(seed), {})
        target = u.get("half1_acc")
        if target is None:
            target = 0.77
            print("  WARNING: no half1_acc for UCS seed %d in %s: target 0.77. Run step 3b again." % (seed, a.ucs_report))
        grid_s = []
        for w in a.snn_widths_a:
            torch.manual_seed(seed)
            t0 = time.time()
            m = SNN(enc.dim, w, T=a.T).to(dev)
            va = train(m, Xtr, ytr, Xva, yva, a.snn_epochs_a, a.lr, a.batch)
            d = {"hidden": w, "val_acc": va, "params": n_params(m), "seconds": round(time.time() - t0, 1)}
            d.update(acc_model(m, a.passes))
            d["gap_half1"] = d["half1"] - target
            grid_s.append((d, m))
            print("  A SNN width %3d  val %.4f  half1 %.4f  gap %+.4f  (half2 %.4f)  %.0fs" % (
                w, va, d["half1"], d["gap_half1"], d["half2"], d["seconds"]), flush=True)
        best_s, ms = pick(grid_s, target)
        torch.save(ms.state_dict(), "models/A_snn_seed%d.pt" % seed)
        grid_m = run_mlps(a.mlp_widths_a, seed, Xtr, ytr, Xva, yva, target, "A")
        best_m, mm = pick(grid_m, target)
        torch.save(mm.state_dict(), "models/A_mlp_seed%d.pt" % seed)
        S["A"] = {"target_ucs_half1": target, "snn": best_s, "mlp": best_m,
                  "snn_within_1_point": bool(abs(best_s["gap_half1"]) <= 0.01),
                  "mlp_within_1_point": bool(abs(best_m["gap_half1"]) <= 0.01),
                  "snn_grid": [g[0] for g in grid_s], "mlp_grid": [g[0] for g in grid_m]}

        # ---- random forest, not matched
        t0 = time.time()
        rf = RandomForestClassifier(n_estimators=a.trees, n_jobs=-1, random_state=seed).fit(Xtr_np, ytr_np)
        S["forest"] = {"trees": a.trees, "seconds": round(time.time() - t0, 1)}
        S["forest"].update(accs(rf.predict(Xte_np).astype(int), yte_np, half1))
        joblib.dump(rf, "models/rf_seed%d.joblib" % seed)

        if u:
            S["ucs"] = {"full": u.get("test_acc"), "half1": u.get("half1_acc"), "half2": u.get("half2_acc")}
        print("  -> B: SNN half1 %.4f | MLP %.4f (width %d)" % (d_b["half1"], best["half1"], best["width"]))
        print("  -> A: target %.4f | SNN %.4f (%d units) | MLP %.4f (width %d) | forest %.4f (not matched)" % (
            target, best_s["half1"], best_s["hidden"], best_m["half1"], best_m["width"], S["forest"]["half1"]))
        report["seeds"][str(seed)] = S
        with open("step3d_report.json", "w") as f:
            json.dump(report, f, indent=2)

    print("\nSTEP 3D DONE. Saved step3d_report.json and the models in models/")


if __name__ == "__main__":
    sys.exit(main())
