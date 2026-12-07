"""
SpikeCheck - Step 3: train the detectors (SNN and MLP) at EQUAL clean accuracy.

WHAT THIS DOES (in plain words)
  We build two "guards" that look at a network record and say "normal" or
  "attack":
    - the MLP: an ordinary neural network (the usual guard);
    - the SNN: a spiking network. It does not work with plain numbers but with
      little electric pulses (spikes) sent over 20 tiny time steps, like a
      neuron that fires or stays quiet.
  To compare them fairly later, both guards must be equally good on clean data.
  So for each random seed we:
    1. train the SNN;
    2. train MLPs of several sizes;
    3. keep the MLP whose accuracy on KDDTest+ is the closest to the SNN's.
  (The attacks come only in later steps. Here nobody attacks anything.)

  The label is simplified to two classes: normal (0) and attack (1).
  [decision pending] Matching on KDDTest+ (the data attacked later) uses the test
  file only to pair two models, never to train them. The alternative is matching on a
  validation part cut from KDDTrain+; both numbers are in the report.

HOW TO RUN (after step 1 and 2, with torch installed)
      python step3_train_models.py
  Options: --seeds 0 1 2   --epochs-snn 30   --epochs-mlp 30   --T 20
  Quick smoke test (a few minutes, CPU):  python step3_train_models.py --smoke
  Saves in the current folder: step3_report.json, encoder.json, models/*.pt
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from step1_data_checks import family
from step2_project_is_valid import CATEGORICAL, FEATURES, load_nslkdd

NUMERIC = [c for c in FEATURES if c not in CATEGORICAL]
# heavy-tailed counts: log(1+x) before scaling
LOG_COLS = ["duration", "src_bytes", "dst_bytes", "hot", "num_compromised",
            "num_root", "num_file_creations", "count", "srv_count"]


def find_file(name):
    here = os.path.dirname(os.path.abspath(__file__))
    for folder in (here, os.path.join(here, "data")):
        p = os.path.join(folder, name)
        if os.path.exists(p):
            return p
    raise SystemExit("File not found: %s. Run download_data.py first." % name)


# ------------------------------------------------------------------ encoder
class Encoder:
    """Turns a table of 41 raw features into numbers between 0 and 1.
    38 numeric columns (log-then-min/max) + one-hot of protocol, service, flag.
    It is fitted on the training file only and can be saved to JSON."""

    def fit(self, df):
        z = self._numeric(df)
        self.lo = z.min(axis=0)
        self.hi = z.max(axis=0)
        self.cats = {c: sorted(df[c].unique().tolist()) for c in CATEGORICAL}
        return self

    def _numeric(self, df):
        z = df[NUMERIC].to_numpy(dtype=np.float64).copy()
        for i, c in enumerate(NUMERIC):
            if c in LOG_COLS:
                z[:, i] = np.log1p(z[:, i])
        return z

    def transform(self, df):
        z = self._numeric(df)
        span = np.where(self.hi > self.lo, self.hi - self.lo, 1.0)
        z = np.clip((z - self.lo) / span, 0.0, 1.0)
        parts = [z]
        for c in CATEGORICAL:
            cats = self.cats[c]
            m = np.zeros((len(df), len(cats)))
            idx = {v: i for i, v in enumerate(cats)}
            for r, v in enumerate(df[c].to_numpy()):
                if v in idx:           # a category never seen in training stays all zeros
                    m[r, idx[v]] = 1.0
            parts.append(m)
        return np.hstack(parts).astype(np.float32)

    @property
    def dim(self):
        return len(NUMERIC) + sum(len(v) for v in self.cats.values())

    def inverse_numeric(self, z):
        """Back from 0..1 numbers to raw values of the 38 numeric columns
        (used by the attacks of step 4). Returns an array (n, 38)."""
        z = np.asarray(z, dtype=np.float64)[:, :len(NUMERIC)]
        span = np.where(self.hi > self.lo, self.hi - self.lo, 1.0)
        v = z * span + self.lo
        for i, c in enumerate(NUMERIC):
            if c in LOG_COLS:
                v[:, i] = np.expm1(v[:, i])
        return v

    def to_json(self):
        return {"numeric": NUMERIC, "log_cols": LOG_COLS, "lo": self.lo.tolist(),
                "hi": self.hi.tolist(), "cats": self.cats}


# ------------------------------------------------------------------- models
class MLP(nn.Module):
    def __init__(self, d_in, h):
        super().__init__()
        h2 = max(h // 2, 2)
        self.net = nn.Sequential(nn.Linear(d_in, h), nn.ReLU(),
                                 nn.Linear(h, h2), nn.ReLU(), nn.Linear(h2, 2))

    def forward(self, x):
        return self.net(x)


class SpikeFn(torch.autograd.Function):
    """A neuron fires (1) when its voltage passes 0, else stays quiet (0).
    A step has no slope, so for learning we pretend it has a smooth one
    (the 'surrogate gradient', fast sigmoid)."""
    SLOPE = 25.0

    @staticmethod
    def forward(ctx, v):
        ctx.save_for_backward(v)
        return (v > 0).to(v.dtype)

    @staticmethod
    def backward(ctx, g):
        (v,) = ctx.saved_tensors
        return g / (1.0 + SpikeFn.SLOPE * v.abs()) ** 2


class SNN(nn.Module):
    """Two layers of leaky integrate-and-fire neurons + a leaky read-out.
    Input values (0..1) become random spikes: a value 0.8 gives a spike at about
    80% of the T time steps (rate coding)."""

    def __init__(self, d_in, h, T=20, beta=0.9, thr=1.0):
        super().__init__()
        self.fc1 = nn.Linear(d_in, h)
        self.fc2 = nn.Linear(h, max(h // 2, 2))
        self.fc3 = nn.Linear(max(h // 2, 2), 2)
        self.T, self.beta, self.thr = T, beta, thr

    def forward(self, x):
        B = x.shape[0]
        m1 = torch.zeros(B, self.fc1.out_features, device=x.device)
        m2 = torch.zeros(B, self.fc2.out_features, device=x.device)
        mo = torch.zeros(B, 2, device=x.device)
        logits = torch.zeros(B, 2, device=x.device)
        for _ in range(self.T):
            s0 = torch.bernoulli(x)                       # input spikes
            m1 = self.beta * m1 + self.fc1(s0)
            s1 = SpikeFn.apply(m1 - self.thr)
            m1 = m1 - s1 * self.thr                       # soft reset
            m2 = self.beta * m2 + self.fc2(s1)
            s2 = SpikeFn.apply(m2 - self.thr)
            m2 = m2 - s2 * self.thr
            mo = self.beta * mo + self.fc3(s2)            # read-out voltage
            logits = logits + mo
        return logits / self.T


def n_params(m):
    return int(sum(p.numel() for p in m.parameters()))


# ----------------------------------------------------------------- training
@torch.no_grad()
def predict(model, X, passes=1, batch=4096):
    """Predicted classes. The SNN is random (random input spikes), so with
    passes > 1 we average its scores over several passes."""
    model.eval()
    out = []
    for i in range(0, len(X), batch):
        xb = X[i:i + batch]
        s = 0
        for _ in range(passes):
            s = s + F.softmax(model(xb), dim=1)
        out.append(s.argmax(1))
    return torch.cat(out)


def accuracy(model, X, y, passes=1):
    return float((predict(model, X, passes) == y).float().mean())


def train(model, Xtr, ytr, Xva, yva, epochs, lr, batch, log=None):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best, best_state = -1.0, None
    n = len(Xtr)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n, device=Xtr.device)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            loss = F.cross_entropy(model(Xtr[idx]), ytr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        va = accuracy(model, Xva, yva)
        if va > best:
            best = va
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if log:
            log(ep + 1, epochs, float(loss.detach()), va)
    model.load_state_dict(best_state)
    return best


def detail(model, X, y_true, labels, passes):
    """Clean metrics on the test file: accuracy, false alarms, detection by family."""
    pred = predict(model, X, passes).cpu().numpy()
    y = y_true.cpu().numpy()
    fams = np.array([family(l) for l in labels])
    out = {"test_acc": float((pred == y).mean()),
           "false_alarm_rate": float(pred[y == 0].mean()),
           "detection_rate": float(pred[y == 1].mean())}
    out["detection_by_family"] = {f: float(pred[fams == f].mean())
                                  for f in ("DoS", "Probe", "R2L", "U2R")}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs-snn", type=int, default=30)
    ap.add_argument("--epochs-mlp", type=int, default=30)
    ap.add_argument("--T", type=int, default=20)
    ap.add_argument("--hidden", type=int, default=128, help="width of the SNN first layer")
    ap.add_argument("--widths", type=int, nargs="+", default=[4, 8, 16, 32, 64, 128, 256],
                    help="MLP widths tried for the matching")
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--passes", type=int, default=5, help="SNN passes averaged on the test file")
    ap.add_argument("--smoke", action="store_true", help="tiny quick test on a small part")
    a = ap.parse_args()
    if a.smoke:
        a.seeds, a.epochs_snn, a.epochs_mlp, a.T, a.widths = [0], 3, 3, 10, [8, 32]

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
    Xte = torch.tensor(enc.transform(test_df), device=dev)
    yte = torch.tensor((test_df["label"] != "normal").to_numpy().astype(np.int64), device=dev)
    test_labels = test_df["label"].tolist()
    train_names = set(train_df["label"])
    unseen = np.array([(l != "normal") and (l not in train_names) for l in test_labels])
    print("Input size: %d numbers per record" % enc.dim)

    os.makedirs("models", exist_ok=True)
    json.dump(enc.to_json(), open("encoder.json", "w"))
    report = {"settings": vars(a), "device": str(dev), "input_dim": enc.dim, "seeds": {}}

    for seed in a.seeds:
        print("\n===== seed %d =====" % seed)
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        # 80% to learn, 20% to choose the best epoch (stratified by class)
        va_mask = np.zeros(len(yall), dtype=bool)
        for c in (0, 1):
            idx = np.where(yall == c)[0]
            va_mask[rng.choice(idx, size=int(0.2 * len(idx)), replace=False)] = True
        Xtr = torch.tensor(Xall[~va_mask], device=dev)
        ytr = torch.tensor(yall[~va_mask], device=dev)
        Xva = torch.tensor(Xall[va_mask], device=dev)
        yva = torch.tensor(yall[va_mask], device=dev)

        # ---- the SNN
        t0 = time.time()
        snn = SNN(enc.dim, a.hidden, T=a.T).to(dev)
        va_snn = train(snn, Xtr, ytr, Xva, yva, a.epochs_snn, a.lr, a.batch,
                       log=lambda e, E, l, v: print("  SNN epoch %d/%d  loss %.3f  val acc %.4f" % (e, E, l, v)))
        d_snn = detail(snn, Xte, yte, test_labels, a.passes)
        d_snn.update(val_acc=va_snn, params=n_params(snn), train_seconds=round(time.time() - t0, 1))
        m = unseen
        pred = predict(snn, Xte, a.passes).cpu().numpy()
        d_snn["detection_unseen_attack_names"] = float(pred[m].mean()) if m.any() else None
        torch.save(snn.state_dict(), "models/snn_seed%d.pt" % seed)
        print("  SNN  val %.4f  TEST %.4f" % (va_snn, d_snn["test_acc"]))

        # ---- MLPs of several widths, keep the one closest to the SNN
        grid = []
        for w in a.widths:
            torch.manual_seed(seed)
            mlp = MLP(enc.dim, w).to(dev)
            t0 = time.time()
            va = train(mlp, Xtr, ytr, Xva, yva, a.epochs_mlp, a.lr, a.batch)
            d = detail(mlp, Xte, yte, test_labels, 1)
            d.update(width=w, val_acc=va, params=n_params(mlp), train_seconds=round(time.time() - t0, 1))
            pred = predict(mlp, Xte, 1).cpu().numpy()
            d["detection_unseen_attack_names"] = float(pred[m].mean()) if m.any() else None
            d["gap_to_snn"] = d["test_acc"] - d_snn["test_acc"]
            grid.append((d, mlp))
            print("  MLP width %3d  val %.4f  TEST %.4f  gap to SNN %+.4f" % (w, va, d["test_acc"], d["gap_to_snn"]))
        best_d, best_mlp = min(grid, key=lambda t: abs(t[0]["gap_to_snn"]))
        torch.save(best_mlp.state_dict(), "models/mlp_seed%d.pt" % seed)
        print("  -> matched MLP: width %d, gap %+.4f (|gap| <= 0.01: %s)" % (
            best_d["width"], best_d["gap_to_snn"], abs(best_d["gap_to_snn"]) <= 0.01))
        report["seeds"][str(seed)] = {
            "snn": d_snn, "mlp_matched": best_d,
            "matched_within_1_point": bool(abs(best_d["gap_to_snn"]) <= 0.01),
            "mlp_grid": [g[0] for g in grid]}

    # ---- summary over seeds
    S = [report["seeds"][str(s)] for s in a.seeds]
    summ = {}
    for key in ("snn", "mlp_matched"):
        accs = np.array([s[key]["test_acc"] for s in S])
        summ[key] = {"test_acc_mean": float(accs.mean()), "test_acc_std": float(accs.std()),
                     "false_alarm_mean": float(np.mean([s[key]["false_alarm_rate"] for s in S])),
                     "detection_by_family_mean": {f: float(np.mean([s[key]["detection_by_family"][f] for s in S]))
                                                  for f in ("DoS", "Probe", "R2L", "U2R")}}
    report["summary"] = summ
    with open("step3_report.json", "w") as f:
        json.dump(report, f, indent=2)
    print("\nSUMMARY  SNN test acc %.4f +- %.4f | matched MLP %.4f +- %.4f" % (
        summ["snn"]["test_acc_mean"], summ["snn"]["test_acc_std"],
        summ["mlp_matched"]["test_acc_mean"], summ["mlp_matched"]["test_acc_std"]))
    print("Saved step3_report.json, encoder.json and models/")


if __name__ == "__main__":
    sys.exit(main())
