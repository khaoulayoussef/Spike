"""
SpikeCheck - Step 4d: an attack that does NOT use gradients, on the SNN and on the MLP.

WHY (in plain words)
  The SNN has random spikes and a step-shaped neuron, so its gradient can lie to the attacker
  ("gradient masking"). If the SNN only looks strong because the gradient lies, an attacker who
  never uses the gradient will fool it just as easily as the MLP.
  This attacker only ASKS the detector questions (scores) and keeps what works:
    1. start from the real attack record;
    2. at each round, change a random few of the allowed columns to the edge of the budget (+eps or -eps);
    3. ask the detector; keep the change only if the detector looks less sure it is an attack;
    4. after all rounds, repair with project() and ask again for the final answer.
  The same number of questions is given to the SNN and to the MLP.

HOW TO RUN (folder results, after steps 3d and 4):
      python ..\\step4d_gradient_free.py --n 600 --seeds 0 1 2 --settings B
  Quick check: python ..\\step4d_gradient_free.py --smoke
  Saves: step4d_results.csv, step4d_report.json
"""
import argparse
import json
import sys
import time

import numpy as np
import pandas as pd
import torch

from step2_project_is_valid import allowed_to_change, load_nslkdd, project
from step3_train_models import MLP, NUMERIC, SNN, Encoder, find_file, predict
from step4c_snn_strong import snn_logits
from testsplit import half_split


@torch.no_grad()
def score(model, kind, x, draws):
    """Higher = the detector is more sure it is an attack (logit attack minus logit normal)."""
    if kind == "snn":
        lg = sum(snn_logits(model, x) for _ in range(draws)) / draws
    else:
        lg = model(x)
    return lg[:, 1] - lg[:, 0]


@torch.no_grad()
def random_search(model, kind, X0, mask, eps, queries, draws, frac, gen):
    best = X0.clone()
    best_s = score(model, kind, best, draws)
    cols = mask.bool()
    for _ in range(queries):
        pick = (torch.rand(best.shape, device=best.device, generator=gen) < frac) & cols
        sign = torch.where(torch.rand(best.shape, device=best.device, generator=gen) < 0.5, -1.0, 1.0)
        cand = best.clone()
        cand = torch.where(pick, X0 + sign * eps, cand)
        cand = torch.min(torch.max(cand, X0 - eps), X0 + eps).clamp(0, 1)
        s = score(model, kind, cand, draws)
        better = s < best_s
        best = torch.where(better[:, None], cand, best)
        best_s = torch.where(better, s, best_s)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--settings", nargs="+", default=["B"])
    ap.add_argument("--levels", nargs="+", default=["L1", "L2", "L3"])
    ap.add_argument("--eps", type=float, nargs="+", default=[0.1, 0.2, 0.4])
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--queries", type=int, nargs="+", default=[50, 200, 500])
    ap.add_argument("--draws", type=int, default=3, help="random draws of the SNN spikes per question")
    ap.add_argument("--frac", type=float, default=0.3, help="share of allowed columns changed per round")
    ap.add_argument("--passes", type=int, default=5)
    ap.add_argument("--report3d", default="step3d_report.json")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        a.n, a.queries, a.eps, a.levels, a.seeds = 60, [5, 10], [0.2], ["L2"], [0]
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
    rows = []
    t0 = time.time()
    for seed in a.seeds:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(pool, min(a.n, len(pool)), replace=False))
        df0 = test_df.iloc[idx].reset_index(drop=True)
        X0_np = enc.transform(df0)
        X0 = torch.tensor(X0_np, device=dev)
        gen = torch.Generator(device=dev)
        gen.manual_seed(1000 + seed)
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
            print("\n== seed %d, setting %s: caught before attack SNN %.3f, MLP %.3f ==" % (
                seed, setting, caught["SNN"].mean(), caught["MLP"].mean()))
            for level in a.levels:
                cols = [c for c in allowed_to_change(level) if c in NUMERIC]
                mask = torch.zeros(enc.dim, device=dev)
                mask[[NUMERIC.index(c) for c in cols]] = 1.0
                for eps in a.eps:
                    out = {}
                    for name, model, kind in (("SNN", snn, "snn"), ("MLP", mlp, "mlp")):
                        for q in a.queries:
                            Xa = random_search(model, kind, X0, mask, eps, q, a.draws, a.frac, gen)
                            x_np = Xa.cpu().numpy()
                            num = enc.inverse_numeric(x_np[:, :len(NUMERIC)])
                            moved = np.abs(x_np[:, :len(NUMERIC)] - X0_np[:, :len(NUMERIC)]) > 1e-9
                            adv = df0.copy()
                            adv[NUMERIC] = np.where(moved, num, df0[NUMERIC].to_numpy(float))
                            fin = project(adv, df0, level)
                            for c in df0.columns:
                                if c not in fin.columns:
                                    fin[c] = df0[c].to_numpy()
                            Xf = torch.tensor(enc.transform(fin), device=dev)
                            p = predict(model, Xf, a.passes if kind == "snn" else 1).cpu().numpy()
                            c = caught[name]
                            succ = float(((p == 0) & c).sum() / max(c.sum(), 1))
                            out[(name, q)] = succ
                            rows.append(dict(seed=seed, setting=setting, level=level, eps=eps, detector=name,
                                             queries=q, success=succ))
                    msg = " | ".join("%s %s" % (n, " ".join("%.2f" % out[(n, q)] for q in a.queries)) for n in ("SNN", "MLP"))
                    print("  %s eps %.2f (queries %s): %s   [%.0f s]" % (level, eps, a.queries, msg, time.time() - t0), flush=True)
            pd.DataFrame(rows).to_csv("step4d_results.csv", index=False)
    df = pd.DataFrame(rows)
    print("\nMEAN OVER SEEDS (success of a question-only attack)")
    print(df.groupby(["setting", "level", "eps", "detector", "queries"])["success"].mean().unstack("detector").round(3).to_string())
    json.dump({"settings": vars(a), "rows": rows}, open("step4d_report.json", "w"))
    print("\nSTEP 4D DONE. Saved step4d_results.csv, step4d_report.json")


if __name__ == "__main__":
    sys.exit(main())
