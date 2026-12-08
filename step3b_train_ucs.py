"""Step 3b: a rule-based detector (UCS family, scikit-ExSTraCS) on NSL-KDD, clean data.

The detector is a set of IF-THEN rules, not a neural network: it has no gradient, so
Step 4 attacks it only from outside (transfer from the MLP / SNN, or by asking it
questions). Here we only train it and measure it on clean data, with the same
numbers as Step 3 (accuracy, false alarms, detection by family, unseen attack names).

Run from the 'results' folder, like the other steps:
    python ..\\step3b_train_ucs.py                  (full run, 3 seeds)
    python ..\\step3b_train_ucs.py --smoke          (tiny check, about a minute)
Output: step3b_report.json, models/ucs_seedN.pkl
"""
import argparse, json, os, pickle, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from step2_project_is_valid import load_nslkdd, FEATURES, CATEGORICAL
from step1_data_checks import find_file, family
from testsplit import half_split


def encode(train, test):
    """Features as numbers for the rules. The three text columns get a whole number per
    value (value seen in training only; a value never seen gets -1). Rules then read
    'protocol_type in {0,1}' or 'src_bytes in [0, 500]'."""
    Xtr = train[FEATURES].copy()
    Xte = test[FEATURES].copy()
    for c in CATEGORICAL:
        cats = {v: i for i, v in enumerate(sorted(train[c].unique()))}
        Xtr[c] = Xtr[c].map(cats)
        Xte[c] = Xte[c].map(cats).fillna(-1)
    return Xtr.to_numpy(float), Xte.to_numpy(float)


def ucs_features(df, ref):
    """The 41 features as numbers for the rules (same coding as encode(); the three
    text columns use the whole numbers of the training file 'ref'). Used by step 4 to
    feed attacked records to UCS."""
    X = df[FEATURES].copy()
    for c in CATEGORICAL:
        cats = {v: i for i, v in enumerate(sorted(ref[c].unique()))}
        X[c] = X[c].map(cats).fillna(-1)
    return X.to_numpy(float)


def metrics(pred, y, fam, label, seen):
    atk = y == 1
    out = {
        "test_acc": float((pred == y).mean()),
        "false_alarm_rate": float((pred[~atk] == 1).mean()),
        "detection_rate": float((pred[atk] == 1).mean()),
        "detection_by_family": {f: float((pred[fam == f] == 1).mean())
                                for f in ("DoS", "Probe", "R2L", "U2R") if (fam == f).any()},
    }
    unseen = atk & ~np.isin(label, list(seen))
    out["detection_unseen_attack_names"] = float((pred[unseen] == 1).mean()) if unseen.any() else None
    return out


def main():
    from skExSTraCS import ExSTraCS
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--n-train", type=int, default=20000, help="training rows used by the rules (a sample)")
    ap.add_argument("--iters", type=int, default=50000, help="learning iterations")
    ap.add_argument("--N", type=int, default=1000, help="maximum number of rules")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        a.seeds, a.n_train, a.iters, a.N = [0], 3000, 3000, 300

    train = load_nslkdd(find_file("KDDTrain+.txt"))
    test = load_nslkdd(find_file("KDDTest+.txt"))
    Xtr_all, Xte = encode(train, test)
    ytr_all = (train["label"] != "normal").to_numpy(int)
    yte = (test["label"] != "normal").to_numpy(int)
    fam = np.array([family(l) for l in test["label"]])
    seen = set(train["label"].unique())
    label = test["label"].to_numpy()
    half1 = half_split(label)      # half 1 = pairing, half 2 = attacks (testsplit.py)

    os.makedirs("models", exist_ok=True)
    report = {"settings": vars(a), "seeds": {}}
    for s in a.seeds:
        rng = np.random.RandomState(s)
        idx = rng.choice(len(ytr_all), min(a.n_train, len(ytr_all)), replace=False)
        t0 = time.time()
        m = ExSTraCS(learning_iterations=a.iters, N=a.N, nu=1, random_state=s)
        m.fit(Xtr_all[idx], ytr_all[idx])
        secs = time.time() - t0
        pred = np.asarray(m.predict(Xte)).astype(int)
        r = metrics(pred, yte, fam, label, seen)
        r["half1_acc"] = float((pred == yte)[half1].mean())
        r["half2_acc"] = float((pred == yte)[~half1].mean())
        np.save(f"ucs_pred_seed{s}.npy", pred)
        r["train_seconds"] = round(secs, 1)
        r["rules"] = len(m.population.popSet)
        report["seeds"][str(s)] = r
        print(f"seed {s}: acc {r['test_acc']:.4f}  false alarms {r['false_alarm_rate']:.3f}  "
              f"rules {r['rules']}  {secs:.0f}s", flush=True)
        try:
            with open(f"models/ucs_seed{s}.pkl", "wb") as f:
                pickle.dump(m, f)
        except Exception as e:  # a big model may refuse to be saved; the report is what matters
            print("   (model not saved:", str(e)[:80], ")")
    accs = [v["test_acc"] for v in report["seeds"].values()]
    report["summary"] = {"test_acc_mean": float(np.mean(accs)), "test_acc_std": float(np.std(accs))}
    print(f"SUMMARY  UCS test acc {np.mean(accs):.4f} +- {np.std(accs):.4f}")
    with open("step3b_report.json", "w") as f:
        json.dump(report, f, indent=1)
    print("Saved step3b_report.json")


if __name__ == "__main__":
    main()
