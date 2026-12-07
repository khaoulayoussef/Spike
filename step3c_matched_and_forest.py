"""
SpikeCheck - Step 3c: models at about 77% (comparison A) and a random forest.

WHAT THIS DOES (in plain words)
  The rule-based detector UCS reaches only about 77% on KDDTest+ (Step 3b), while our
  SNN and MLP reach about 80%. For comparison A we need an SNN and an MLP that are
  as good as UCS, no better. So, for each seed:
    1. train SNNs of several SMALL sizes and keep the one whose accuracy on KDDTest+ is
       the closest to the UCS accuracy of that seed (the target);
    2. train MLPs of several sizes and keep the closest to the same target;
    3. train a random forest (a forest of yes/no questions, no gradient at all). It is
       NOT matched to anything: it is a witness that has no gradient, and it shows the
       level that a standard detector reaches.
  (No attack here. Nobody tricks anybody yet.)

  The test file is used only to PAIR models, never to train them.

HOW TO RUN (after steps 1, 2, 3, with torch and scikit-learn installed)
      cd /d D:\\spk\\spikecheck\\results
      python ..\\step3c_matched_and_forest.py
  Options: --targets 0.7704 0.7563 0.7782 (UCS test accuracy of seeds 0, 1, 2)
           --snn-widths 8 16 32   --snn-epochs 30   --seeds 0 1 2
  Quick check:  python ..\\step3c_matched_and_forest.py --smoke
  Saves in the current folder: step3c_report.json, models/snnA_seedN.pt, models/mlpA_seedN.pt
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

from step1_data_checks import family  # noqa: F401  (same module as the other steps)
from step2_project_is_valid import load_nslkdd
from step3_train_models import (Encoder, MLP, SNN, detail, find_file, n_params, predict,
                                train)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--targets", type=float, nargs="+", default=[0.7704, 0.7563, 0.7782],
                    help="UCS test accuracy of each seed (step 3b, 20,000 rows run)")
    ap.add_argument("--snn-widths", type=int, nargs="+", default=[8, 16, 32])
    ap.add_argument("--snn-epochs", type=int, default=30)
    ap.add_argument("--mlp-widths", type=int, nargs="+", default=[2, 4, 8, 16, 32, 64])
    ap.add_argument("--mlp-epochs", type=int, default=30)
    ap.add_argument("--T", type=int, default=20)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--passes", type=int, default=5)
    ap.add_argument("--trees", type=int, default=200)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        a.seeds, a.snn_widths, a.snn_epochs, a.mlp_widths, a.mlp_epochs, a.T, a.trees = \
            [0], [8, 16], 3, [4, 8], 3, 10, 30
    if len(a.targets) < len(a.seeds):
        sys.exit("Need one target per seed: --targets has %d values, --seeds has %d"
                 % (len(a.targets), len(a.seeds)))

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
    Xte = torch.tensor(Xte_np, device=dev)
    yte = torch.tensor(yte_np, device=dev)
    test_labels = test_df["label"].tolist()
    train_names = set(train_df["label"])
    unseen = np.array([(l != "normal") and (l not in train_names) for l in test_labels])

    os.makedirs("models", exist_ok=True)
    report = {"settings": vars(a), "device": str(dev), "seeds": {}}

    def add_unseen(d, pred):
        d["detection_unseen_attack_names"] = float(pred[unseen].mean()) if unseen.any() else None

    for si, seed in enumerate(a.seeds):
        target = a.targets[si]
        print("\n===== seed %d   target (UCS accuracy) %.4f =====" % (seed, target))
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        # same cut as step 3: 80% to learn, 20% to choose the best epoch
        va_mask = np.zeros(len(yall), dtype=bool)
        for c in (0, 1):
            idx = np.where(yall == c)[0]
            va_mask[rng.choice(idx, size=int(0.2 * len(idx)), replace=False)] = True
        Xtr_np, ytr_np = Xall[~va_mask], yall[~va_mask]
        Xtr = torch.tensor(Xtr_np, device=dev)
        ytr = torch.tensor(ytr_np, device=dev)
        Xva = torch.tensor(Xall[va_mask], device=dev)
        yva = torch.tensor(yall[va_mask], device=dev)

        # ---- 1. SNNs of small sizes
        snn_grid = []
        for w in a.snn_widths:
            torch.manual_seed(seed)
            t0 = time.time()
            snn = SNN(enc.dim, w, T=a.T).to(dev)
            va = train(snn, Xtr, ytr, Xva, yva, a.snn_epochs, a.lr, a.batch,
                       log=lambda e, E, l, v: print("    SNN epoch %d/%d  loss %.3f  val %.4f" % (e, E, l, v), flush=True))
            d = detail(snn, Xte, yte, test_labels, a.passes)
            d.update(width=w, val_acc=va, params=n_params(snn), train_seconds=round(time.time() - t0, 1))
            add_unseen(d, predict(snn, Xte, a.passes).cpu().numpy())
            d["gap_to_target"] = d["test_acc"] - target
            snn_grid.append((d, snn))
            print("  SNN width %3d  val %.4f  TEST %.4f  gap to UCS %+.4f  (%.0fs)" % (
                w, va, d["test_acc"], d["gap_to_target"], d["train_seconds"]), flush=True)
        best_snn, best_snn_model = min(snn_grid, key=lambda t: abs(t[0]["gap_to_target"]))
        torch.save(best_snn_model.state_dict(), "models/snnA_seed%d.pt" % seed)

        # ---- 2. MLPs
        mlp_grid = []
        for w in a.mlp_widths:
            torch.manual_seed(seed)
            t0 = time.time()
            mlp = MLP(enc.dim, w).to(dev)
            va = train(mlp, Xtr, ytr, Xva, yva, a.mlp_epochs, a.lr, a.batch)
            d = detail(mlp, Xte, yte, test_labels, 1)
            d.update(width=w, val_acc=va, params=n_params(mlp), train_seconds=round(time.time() - t0, 1))
            add_unseen(d, predict(mlp, Xte, 1).cpu().numpy())
            d["gap_to_target"] = d["test_acc"] - target
            mlp_grid.append((d, mlp))
            print("  MLP width %3d  val %.4f  TEST %.4f  gap to UCS %+.4f" % (w, va, d["test_acc"], d["gap_to_target"]))
        best_mlp, best_mlp_model = min(mlp_grid, key=lambda t: abs(t[0]["gap_to_target"]))
        torch.save(best_mlp_model.state_dict(), "models/mlpA_seed%d.pt" % seed)

        # ---- 3. random forest (not matched)
        t0 = time.time()
        rf = RandomForestClassifier(n_estimators=a.trees, n_jobs=-1, random_state=seed)
        rf.fit(Xtr_np, ytr_np)
        pred = rf.predict(Xte_np).astype(int)
        atk = yte_np == 1
        fam = np.array([family(l) for l in test_labels])
        rfd = {"test_acc": float((pred == yte_np).mean()),
               "val_acc": float((rf.predict(Xall[va_mask]) == yall[va_mask]).mean()),
               "false_alarm_rate": float((pred[~atk] == 1).mean()),
               "detection_rate": float((pred[atk] == 1).mean()),
               "detection_by_family": {f: float((pred[fam == f] == 1).mean())
                                       for f in ("DoS", "Probe", "R2L", "U2R") if (fam == f).any()},
               "trees": a.trees, "train_seconds": round(time.time() - t0, 1)}
        add_unseen(rfd, pred)
        print("  RandomForest  val %.4f  TEST %.4f  false alarms %.3f" % (
            rfd["val_acc"], rfd["test_acc"], rfd["false_alarm_rate"]))

        print("  -> matched to UCS %.4f:  SNN width %d (%.4f)   MLP width %d (%.4f)" % (
            target, best_snn["width"], best_snn["test_acc"], best_mlp["width"], best_mlp["test_acc"]))
        report["seeds"][str(seed)] = {
            "target_ucs_acc": target,
            "snn_A": best_snn, "mlp_A": best_mlp, "forest": rfd,
            "snn_A_within_1_point": bool(abs(best_snn["gap_to_target"]) <= 0.01),
            "mlp_A_within_1_point": bool(abs(best_mlp["gap_to_target"]) <= 0.01),
            "snn_grid": [g[0] for g in snn_grid], "mlp_grid": [g[0] for g in mlp_grid]}
        with open("step3c_report.json", "w") as f:  # saved after each seed
            json.dump(report, f, indent=2)

    S = [report["seeds"][str(s)] for s in a.seeds]
    summ = {}
    for key in ("snn_A", "mlp_A", "forest"):
        accs = np.array([s[key]["test_acc"] for s in S])
        summ[key] = {"test_acc_mean": float(accs.mean()), "test_acc_std": float(accs.std()),
                     "false_alarm_mean": float(np.mean([s[key]["false_alarm_rate"] for s in S])),
                     "detection_by_family_mean": {f: float(np.mean([s[key]["detection_by_family"][f] for s in S]))
                                                  for f in ("DoS", "Probe", "R2L", "U2R")}}
    report["summary"] = summ
    with open("step3c_report.json", "w") as f:
        json.dump(report, f, indent=2)
    print("\nSUMMARY  SNN(A) %.4f | MLP(A) %.4f | forest %.4f | UCS targets %s" % (
        summ["snn_A"]["test_acc_mean"], summ["mlp_A"]["test_acc_mean"],
        summ["forest"]["test_acc_mean"], a.targets[:len(a.seeds)]))
    print("Saved step3c_report.json and models/")


if __name__ == "__main__":
    sys.exit(main())
