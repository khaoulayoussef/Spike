"""
SpikeCheck - Step 4: attack the detectors, with project() after every attack.

WHAT THIS DOES (in plain words)
  We take the real attack records of HALF 2 of KDDTest+ (never used to pair the models).
  For each detector we ask: "how many of the attacks that you catch today can a
  trickster make you miss?". The trickster may only change numbers a real attacker could
  change (levels L1, L2, L3 of step 2), and every disguised record is repaired by
  project() so that it is a legal record. We also run a level L0 with no rule at all,
  to see what the rules change.

  Detectors: MLP, SNN, random forest, UCS (rules).  Settings: B (main) and A (control).
  Attacks (v1):
    - white-box PGD on the MLP and on the SNN. For the SNN the gradient goes through
      the random input spikes with a straight-through trick and is averaged over
      --eot random draws (EOT); the surrogate gradient is the one used for training.
    - transfer: the same disguised records are shown to the other detectors, and a
      PGD on an independent small MLP (the "surrogate") is shown to all of them. This is
      the only way to attack the forest and UCS, which have no gradient.
    - a random-noise baseline with the same budget.
  Budget eps: the largest change allowed on each changeable number, in encoded units
  (every number is scaled between 0 and 1 after log for the heavy ones).
  NOT in v1 (to add): other shapes of surrogate gradient, query-based attacks, minimal
  budget, per-family results, masking diagnostics.

HOW TO RUN (after steps 3, 3b, 3d, in the 'results' folder)
      python ..\\step4_attacks.py --seeds 0 --max-attacks 1500          (first, short)
      python ..\\step4_attacks.py                                         (complete)
  Quick check:  python ..\\step4_attacks.py --smoke
  Saves: step4_results.csv and step4_report.json
"""
import argparse
import json
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from step2_project_is_valid import allowed_to_change, is_valid, load_nslkdd, project
from step3_train_models import Encoder, MLP, NUMERIC, SNN, SpikeFn, find_file, predict, train
from step3b_train_ucs import ucs_features
from testsplit import half_split


def snn_logits_ste(model, x):
    """Same as SNN.forward, but the random input spikes let the gradient through
    (straight-through): spike = x + (Bernoulli(x) - x).detach()."""
    B = x.shape[0]
    m1 = torch.zeros(B, model.fc1.out_features, device=x.device)
    m2 = torch.zeros(B, model.fc2.out_features, device=x.device)
    mo = torch.zeros(B, 2, device=x.device)
    logits = torch.zeros(B, 2, device=x.device)
    for _ in range(model.T):
        s0 = x + (torch.bernoulli(x.detach()) - x).detach()
        m1 = model.beta * m1 + model.fc1(s0)
        s1 = SpikeFn.apply(m1 - model.thr)
        m1 = m1 - s1 * model.thr
        m2 = model.beta * m2 + model.fc2(s1)
        s2 = SpikeFn.apply(m2 - model.thr)
        m2 = m2 - s2 * model.thr
        mo = model.beta * mo + model.fc3(s2)
        logits = logits + mo
    return logits / model.T


def pgd(model, X0, mask, eps, steps, eot, kind, batch=2048):
    """Projected gradient descent on the loss 'the detector says normal (class 0)'.
    Only the columns of 'mask' move; each moves at most eps; values stay in 0..1."""
    out = []
    alpha = 2.5 * eps / steps
    for i in range(0, len(X0), batch):
        xb0 = X0[i:i + batch]
        x = xb0.clone()
        target = torch.zeros(len(xb0), dtype=torch.long, device=xb0.device)
        for _ in range(steps):
            x.requires_grad_(True)
            loss = 0
            for _e in range(eot if kind == "snn" else 1):
                logits = snn_logits_ste(model, x) if kind == "snn" else model(x)
                loss = loss + F.cross_entropy(logits, target, reduction="sum")
            g, = torch.autograd.grad(loss, x)
            x = x.detach() - alpha * g.sign() * mask
            x = torch.min(torch.max(x, xb0 - eps), xb0 + eps).clamp(0, 1)
        out.append(x.detach())
    return torch.cat(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--settings", nargs="+", default=["B", "A"])
    ap.add_argument("--levels", nargs="+", default=["L0", "L1", "L2", "L3"])
    ap.add_argument("--eps", type=float, nargs="+", default=[0.05, 0.1, 0.2, 0.4])
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--eot", type=int, default=4)
    ap.add_argument("--max-attacks", type=int, default=4000)
    ap.add_argument("--passes", type=int, default=5)
    ap.add_argument("--report3d", default="step3d_report.json")
    ap.add_argument("--no-ucs", action="store_true", help="skip UCS (slow: about 1,000 records a second)")
    ap.add_argument("--out", default="step4", help="prefix of the saved files (step4 -> step4_results.csv)")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        a.seeds, a.levels, a.eps, a.steps, a.eot, a.max_attacks, a.passes = [0], ["L0", "L2"], [0.1, 0.4], 5, 2, 300, 2

    import joblib
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", dev, torch.cuda.get_device_name(0) if dev.type == "cuda" else "")
    rep3d = json.load(open(a.report3d))
    T = rep3d["settings"]["T"]
    train_df = load_nslkdd(find_file("KDDTrain+.txt"))
    test_df = load_nslkdd(find_file("KDDTest+.txt"))
    if a.smoke:
        train_df = train_df.sample(8000, random_state=0).reset_index(drop=True)
        test_df = test_df.sample(3000, random_state=0).reset_index(drop=True)
    enc = Encoder().fit(train_df)
    Xall = enc.transform(train_df)
    yall = (train_df["label"] != "normal").to_numpy().astype(np.int64)
    y_te = (test_df["label"] != "normal").to_numpy().astype(np.int64)
    half1 = half_split(test_df["label"].to_numpy())
    pool = np.where((~half1) & (y_te == 1))[0]                 # attack records of half 2
    print("Attack records in half 2: %d" % len(pool))

    rows = []
    t_start = time.time()
    for seed in a.seeds:
        rng = np.random.default_rng(seed)
        idx = pool if len(pool) <= a.max_attacks else rng.choice(pool, a.max_attacks, replace=False)
        df0 = test_df.iloc[np.sort(idx)].reset_index(drop=True)
        X0_np = enc.transform(df0)
        X0 = torch.tensor(X0_np, device=dev)
        print("\n##### seed %d: %d attack records #####" % (seed, len(df0)))

        # the independent surrogate MLP (never one of the detectors)
        torch.manual_seed(1000 + seed)
        r2 = np.random.default_rng(1000 + seed)
        va_mask = np.zeros(len(yall), dtype=bool)
        for c in (0, 1):
            ii = np.where(yall == c)[0]
            va_mask[r2.choice(ii, size=int(0.2 * len(ii)), replace=False)] = True
        sur = MLP(enc.dim, 64).to(dev)
        train(sur, torch.tensor(Xall[~va_mask], device=dev), torch.tensor(yall[~va_mask], device=dev),
              torch.tensor(Xall[va_mask], device=dev), torch.tensor(yall[va_mask], device=dev), 30, 2e-3, 512)
        sur.eval()
        for p in sur.parameters():
            p.requires_grad_(False)

        rf = joblib.load("models/rf_seed%d.joblib" % seed)
        ucs = None
        if not a.no_ucs:
            ucs = pickle.load(open("models/ucs_seed%d.pkl" % seed, "rb"))
        S3 = rep3d["seeds"][str(seed)]

        for setting in a.settings:
            S = S3[setting]
            snn_h, mlp_w = S["snn"]["hidden"], S["mlp"]["width"]
            snn = SNN(enc.dim, snn_h, T=T).to(dev)
            snn.load_state_dict(torch.load("models/%s_snn_seed%d.pt" % (setting, seed), map_location=dev))
            mlp = MLP(enc.dim, mlp_w).to(dev)
            mlp.load_state_dict(torch.load("models/%s_mlp_seed%d.pt" % (setting, seed), map_location=dev))
            for m in (snn, mlp):
                m.eval()
                for p in m.parameters():
                    p.requires_grad_(False)
            print("\n== seed %d, setting %s: SNN %d units, MLP %d units ==" % (seed, setting, snn_h, mlp_w))

            def evaluate(df, X_np):
                X = torch.tensor(X_np, device=dev)
                res = {"MLP": predict(mlp, X, 1).cpu().numpy(), "SNN": predict(snn, X, a.passes).cpu().numpy(),
                       "RF": rf.predict(X_np).astype(int)}
                if ucs is not None:
                    res["UCS"] = np.asarray(ucs.predict(ucs_features(df, train_df))).astype(int)
                return res

            clean = evaluate(df0, X0_np)
            detected = {d: (p == 1) for d, p in clean.items()}
            print("  attacks caught on clean data: " + ", ".join("%s %.3f" % (d, m.mean()) for d, m in detected.items()))

            for level in a.levels:
                cols = NUMERIC if level == "L0" else [c for c in allowed_to_change(level) if c in NUMERIC]
                mask = torch.zeros(enc.dim, device=dev)
                mask[[NUMERIC.index(c) for c in cols]] = 1.0
                for eps in a.eps:
                    crafted = {}
                    crafted["MLP"] = pgd(mlp, X0, mask, eps, a.steps, 1, "mlp")
                    crafted["SNN"] = pgd(snn, X0, mask, eps, a.steps, a.eot, "snn")
                    crafted["surrogate"] = pgd(sur, X0, mask, eps, a.steps, 1, "mlp")
                    sign = torch.sign(torch.rand_like(X0) - 0.5)
                    crafted["random"] = (X0 + eps * sign * mask).clamp(0, 1)
                    for crafted_on, xa in crafted.items():
                        x_np = xa.cpu().numpy()
                        num = enc.inverse_numeric(x_np[:, :len(NUMERIC)])
                        moved = np.abs(x_np[:, :len(NUMERIC)] - X0_np[:, :len(NUMERIC)]) > 1e-9
                        df_adv = df0.copy()
                        df_adv[NUMERIC] = np.where(moved, num, df0[NUMERIC].to_numpy(float))
                        if level == "L0":
                            df_fin, X_fin, v_before, v_after = df_adv, x_np, None, None
                        else:
                            v_before = float(is_valid(df_adv, df0, level).mean())
                            df_fin = project(df_adv, df0, level)
                            for c in df0.columns:                      # keep label etc.
                                if c not in df_fin.columns:
                                    df_fin[c] = df0[c].to_numpy()
                            v_after = float(is_valid(df_fin, df0, level).mean())
                            X_fin = enc.transform(df_fin)
                        adv = evaluate(df_fin, X_fin)
                        for det, pred in adv.items():
                            d = detected[det]
                            succ = float((pred[d] == 0).mean()) if d.any() else float("nan")
                            kind = ("white-box" if crafted_on == det else
                                    "random" if crafted_on == "random" else "transfer")
                            rows.append({"seed": seed, "setting": setting, "level": level, "eps": eps,
                                         "crafted_on": crafted_on, "detector": det, "kind": kind,
                                         "n_caught_clean": int(d.sum()), "success_rate": succ,
                                         "valid_before_project": v_before, "valid_after_project": v_after})
                    best = {det: max([r["success_rate"] for r in rows[-4 * len(adv):]
                                      if r["detector"] == det and r["kind"] != "random"] or [float("nan")])
                            for det in adv}
                    print("  %s eps %.2f  best attack success: %s   valid before project: %s   [%.0f min]" % (
                        level, eps, ", ".join("%s %.2f" % (k, v) for k, v in best.items()),
                        "n/a" if level == "L0" else "%.3f" % rows[-1]["valid_before_project"],
                        (time.time() - t_start) / 60), flush=True)
                pd.DataFrame(rows).to_csv(a.out + "_results.csv", index=False)

    df = pd.DataFrame(rows)
    df.to_csv(a.out + "_results.csv", index=False)
    with open(a.out + "_report.json", "w") as f:
        json.dump({"settings": vars(a), "rows": rows}, f)
    print("\nSTEP 4 DONE. Saved step4_results.csv and step4_report.json")


if __name__ == "__main__":
    sys.exit(main())
