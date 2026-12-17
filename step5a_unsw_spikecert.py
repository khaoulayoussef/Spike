"""
SpikeCheck - Step 5a: SpikeCert on a SECOND data set, UNSW-NB15

WHY (in plain words)
  Until now everything was measured on NSL-KDD only. A reviewer will say: "one data set is not
  enough". UNSW-NB15 is a more modern set (flows from 2015, 9 attack kinds). Here we repeat the
  SpikeCert proof (step 4k) on it, with the SAME certificate code (imported from step4k_spikecert.py).
  Nothing in the proof changes: random spikes with a noise floor gamma on the columns the attacker
  can move, a majority vote of random draws, and a certificate only if the probability of "attack"
  stays above 50% even after the worst change inside the box of size delta.

DATA
  Official partition files: UNSW_NB15_training-set.csv (175,341 rows) and UNSW_NB15_testing-set.csv
  (82,332 rows). Run download_unsw.py once. The columns id, attack_cat and label are not inputs.
  Binary task: label 0 = normal, label 1 = attack.
  Same protocol as NSL-KDD: the testing file is cut in two halves with a fixed number
  (half 1 = clean accuracy, half 2 = the attack records).

THE THREE LEVELS (draft, [VERIFY]: this mapping is ours, built like the NSL-KDD one)
  L1  the flow's own size and timing, with the columns that are computed from them
      (the attacker who sends more bytes also changes the rate, the load and the mean packet size):
      dur, spkts, dpkts, sbytes, dbytes, rate, sload, dload, sinpkt, dinpkt, smean, dmean, sjit, djit  (14)
  L2  L1 + the source TTL and the columns computed from it, the TCP window and the handshake timings:
      sttl, ct_state_ttl, swin, tcprtt, synack, ackdat                                          (20)
  L3  L2 + the counters over the last 100 connections (an attacker who opens other connections moves them):
      ct_srv_src, ct_dst_ltm, ct_src_dport_ltm, ct_dst_sport_ltm, ct_dst_src_ltm, ct_src_ltm,
      ct_srv_dst, ct_flw_http_mthd, ct_ftp_cmd                                                  (29)
  Never movable: proto, service, state, dttl (set by the destination), sloss, dloss, stcpb, dtcpb, dwin,
  trans_depth, response_body_len, is_ftp_login, is_sm_ips_ports.
  Remark: L1 here has 14 columns (NSL-KDD L1 had 5) because in UNSW-NB15 the size columns come with
  their computed partners; so L1 here is closer to the NSL-KDD level L2 in width.
  Option --no-ttl removes sttl, dttl and ct_state_ttl from the inputs (the TTL columns are known to
  separate the classes very easily in this data set; it is a good "leakage check" run).

WHAT IT PRINTS
  For each gamma: clean accuracy of the smoothed network on half 1 (with its detection rate and false
  alarm rate), attack records caught, the share of CERTIFIED records for each delta, the median
  certified radius, and the safety test with the strong attack (certified AND fooled must be 0).
  Before: a random forest on the same split (reference only), and what delta means in bytes and seconds.

HOW TO RUN (folder results), one line at a time:
      python ..\\download_unsw.py            (once, from the folder spikecheck)
      python ..\\step5a_unsw_spikecert.py --seed 0 --level L1 --gammas 0.0 0.4
  Quick check:  python ..\\step5a_unsw_spikecert.py --smoke
  Saves: step5a_<level>_s<seed>_results.csv and step5a_<level>_s<seed>_report.json
         (one pair of files for each level and seed, so nothing is overwritten)
"""
import argparse
import json
import sys
import time

import numpy as np
import pandas as pd
import torch

from step3_train_models import SpikeFn, find_file, predict, train
from step4k_spikecert import CertSNN, attack, lower_bound, p_attack, tv_bound

CATEGORICAL = ["proto", "service", "state"]
NOT_INPUT = ["id", "attack_cat", "label"]
LOG_COLS = ["dur", "spkts", "dpkts", "sbytes", "dbytes", "rate", "sload", "dload", "sloss", "dloss",
            "sinpkt", "dinpkt", "sjit", "djit", "smean", "dmean", "response_body_len"]

L1_COLS = ["dur", "spkts", "dpkts", "sbytes", "dbytes", "rate", "sload", "dload",
           "sinpkt", "dinpkt", "smean", "dmean", "sjit", "djit"]
L2_COLS = L1_COLS + ["sttl", "ct_state_ttl", "swin", "tcprtt", "synack", "ackdat"]
L3_COLS = L2_COLS + ["ct_srv_src", "ct_dst_ltm", "ct_src_dport_ltm", "ct_dst_sport_ltm",
                     "ct_dst_src_ltm", "ct_src_ltm", "ct_srv_dst", "ct_flw_http_mthd", "ct_ftp_cmd"]
LEVELS = {"L1": L1_COLS, "L2": L2_COLS, "L3": L3_COLS}
TTL_COLS = ["sttl", "dttl", "ct_state_ttl"]
SPLIT_SEED = 2026


def load_unsw(name):
    df = pd.read_csv(find_file(name), encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    return df


class UEncoder:
    """Same idea as the NSL-KDD encoder: log1p on heavy-tailed columns, min-max to 0..1 fitted on the
    training file only, then one-hot of proto, service, state (a value never seen in training = zeros)."""

    def __init__(self, numeric):
        self.numeric = list(numeric)

    def _num(self, df):
        z = df[self.numeric].to_numpy(dtype=np.float64).copy()
        for i, c in enumerate(self.numeric):
            if c in LOG_COLS:
                z[:, i] = np.log1p(z[:, i])
        return z

    def fit(self, df):
        z = self._num(df)
        self.lo, self.hi = z.min(axis=0), z.max(axis=0)
        self.cats = {c: sorted(df[c].unique().tolist()) for c in CATEGORICAL}
        return self

    def transform(self, df):
        z = self._num(df)
        span = np.where(self.hi > self.lo, self.hi - self.lo, 1.0)
        parts = [np.clip((z - self.lo) / span, 0.0, 1.0)]
        for c in CATEGORICAL:
            idx = {v: i for i, v in enumerate(self.cats[c])}
            m = np.zeros((len(df), len(idx)))
            for r, v in enumerate(df[c].to_numpy()):
                if v in idx:
                    m[r, idx[v]] = 1.0
            parts.append(m)
        return np.hstack(parts).astype(np.float32)

    @property
    def dim(self):
        return len(self.numeric) + sum(len(v) for v in self.cats.values())

    def span(self, col):
        i = self.numeric.index(col)
        return float(self.hi[i] - self.lo[i])


def half_split(cats):
    """True = half 1 (clean accuracy), False = half 2 (attacks); same share of every attack kind."""
    rng = np.random.default_rng(SPLIT_SEED)
    half1 = np.zeros(len(cats), dtype=bool)
    for f in sorted(set(cats)):
        idx = np.where(cats == f)[0]
        idx = idx[rng.permutation(len(idx))]
        half1[idx[: (len(idx) + 1) // 2]] = True
    return half1


def rates(pred, y):
    return float((pred == y).mean()), float(pred[y == 1].mean()), float(pred[y == 0].mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--level", default="L1", choices=list(LEVELS))
    ap.add_argument("--gammas", type=float, nargs="+", default=[0.0, 0.4])
    ap.add_argument("--deltas", type=float, nargs="+", default=[0.01, 0.03, 0.05, 0.1])
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--check-draws", type=int, default=500)
    ap.add_argument("--alpha", type=float, default=0.001)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--eot", type=int, default=4)
    ap.add_argument("--restarts", type=int, default=2)
    ap.add_argument("--slopes", type=float, nargs="+", default=[25.0, 5.0])
    ap.add_argument("--snn-epochs", type=int, default=30)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--T", type=int, default=20)
    ap.add_argument("--lr", type=float, default=0.002)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--no-ttl", action="store_true", help="remove sttl, dttl, ct_state_ttl from the inputs")
    ap.add_argument("--no-rf", action="store_true", help="skip the random-forest reference")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        a.n, a.draws, a.check_draws, a.steps, a.eot, a.restarts = 60, 40, 20, 3, 2, 2
        a.gammas, a.deltas, a.slopes, a.snn_epochs, a.hidden = [0.0, 0.4], [0.02, 0.05], [25.0], 2, 32
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", dev)
    tr = load_unsw("UNSW_NB15_training-set.csv")
    te = load_unsw("UNSW_NB15_testing-set.csv")
    if a.smoke:
        tr = tr.sample(8000, random_state=0).reset_index(drop=True)
        te = te.sample(6000, random_state=0).reset_index(drop=True)
    print("Training rows %d (attacks %.3f) | testing rows %d (attacks %.3f)"
          % (len(tr), tr["label"].mean(), len(te), te["label"].mean()))
    numeric = [c for c in tr.columns if c not in CATEGORICAL + NOT_INPUT]
    if a.no_ttl:
        numeric = [c for c in numeric if c not in TTL_COLS]
        print("Option --no-ttl: removed", ", ".join(TTL_COLS))
    enc = UEncoder(numeric).fit(tr)
    print("Inputs: %d numeric + one-hot = %d dimensions" % (len(numeric), enc.dim))

    cols = [c for c in LEVELS[a.level] if c in numeric]
    cidx = [numeric.index(c) for c in cols]
    mask = torch.zeros(enc.dim, device=dev)
    mask[cidx] = 1.0
    print("Level %s: %d movable columns: %s" % (a.level, len(cols), ", ".join(cols)))
    print("What a change delta means (encoded units; sbytes and dur are log-scaled):")
    for d in a.deltas:
        sb = np.exp(d * enc.span("sbytes")) if "sbytes" in numeric else float("nan")
        du = np.exp(d * enc.span("dur")) if "dur" in numeric else float("nan")
        print("   delta %.2f ~ sbytes x%.1f, dur x%.1f (about, on a record with a nonzero value)" % (d, sb, du))

    Xall = enc.transform(tr)
    yall = tr["label"].to_numpy().astype(np.int64)
    half1 = half_split(te["attack_cat"].to_numpy())
    yte = te["label"].to_numpy().astype(np.int64)
    seed = a.seed
    rng = np.random.default_rng(seed)
    va_mask = np.zeros(len(yall), dtype=bool)
    for c in (0, 1):
        idx = np.where(yall == c)[0]
        va_mask[rng.choice(idx, size=int(0.2 * len(idx)), replace=False)] = True
    Xtr = torch.tensor(Xall[~va_mask], device=dev)
    ytr = torch.tensor(yall[~va_mask], device=dev)
    Xva = torch.tensor(Xall[va_mask], device=dev)
    yva = torch.tensor(yall[va_mask], device=dev)
    X1_np = enc.transform(te[half1].reset_index(drop=True))
    X1 = torch.tensor(X1_np, device=dev)
    y1_np = yte[half1]
    y1 = torch.tensor(y1_np, device=dev)
    pool = np.where((~half1) & (yte == 1))[0]
    rng2 = np.random.default_rng(seed)
    idx = np.sort(rng2.choice(pool, min(a.n, len(pool)), replace=False))
    X0_np = enc.transform(te.iloc[idx].reset_index(drop=True))
    X0 = torch.tensor(X0_np, device=dev)
    print("Half 1: %d rows (clean accuracy) | attack pool of half 2: %d records, %d used"
          % (half1.sum(), len(pool), len(idx)))

    report = {"settings": vars(a), "movable": cols, "rf": None, "gammas": {}}
    if not a.no_rf:
        try:
            from sklearn.ensemble import RandomForestClassifier
            t0 = time.time()
            rf = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=seed)
            rf.fit(Xall[~va_mask], yall[~va_mask])
            acc, det, fa = rates(rf.predict(X1_np), y1_np)
            print("\nReference, random forest on half 1: accuracy %.4f | detection %.3f | false alarms %.3f [%.0f s]"
                  % (acc, det, fa, time.time() - t0))
            report["rf"] = {"acc": acc, "detection": det, "false_alarm": fa}
        except ImportError:
            print("\n(scikit-learn not found: no random-forest reference)")

    rows, t0 = [], time.time()
    fine = np.linspace(0.0, 0.30, 301)
    tag = "step5a_%s_s%d%s%s%s" % (a.level, seed, "_nottl" if a.no_ttl else "",
                                   "_T%d" % a.T if a.T != 20 else "",
                                   "_d%d" % a.draws if a.draws != 1000 else "")
    for g in a.gammas:
        torch.manual_seed(seed)
        model = CertSNN(enc.dim, a.hidden, a.T, g, mask).to(dev)
        va = train(model, Xtr, ytr, Xva, yva, a.snn_epochs, a.lr, a.batch)
        model.eval()
        for p_ in model.parameters():
            p_.requires_grad_(False)
        pred1 = predict(model, X1, 11).cpu().numpy()
        acc1, det1, fa1 = rates(pred1, y1_np)
        k = p_attack(model, X0, a.draws)
        phat = k / a.draws
        plow = lower_bound(k, a.draws, a.alpha)
        caught = phat > 0.5
        print("\ngamma %.2f | val %.4f | smoothed accuracy half1 %.4f (detection %.3f, false alarms %.3f) "
              "| attack records caught %.3f | [%.0f s]"
              % (g, va, acc1, det1, fa1, caught.mean(), time.time() - t0), flush=True)
        xm = X0_np[:, cidx]
        radius = np.zeros(len(xm))
        for d in fine[1:]:
            ok = (plow - tv_bound(xm, g, d, a.T)) > 0.5
            radius = np.where(ok & (radius >= d - 1e-9 - (fine[1] - fine[0])), d, radius)
        gres = {"val": va, "acc_half1": acc1, "detection_half1": det1, "false_alarm_half1": fa1,
                "caught": float(caught.mean()),
                "median_radius_caught": float(np.median(radius[caught])) if caught.any() else 0.0}
        print("   median certified radius among caught records: %.3f   (share with radius > 0: %.3f)"
              % (gres["median_radius_caught"], float((radius[caught] > 0).mean()) if caught.any() else 0))
        cert_at = {}
        for d in a.deltas:
            cert = (plow - tv_bound(xm, g, d, a.T)) > 0.5
            cert_at[d] = cert
            print("   delta %.2f | certified: %.3f of all attack records, %.3f of caught ones"
                  % (d, cert.mean(), cert[caught].mean() if caught.any() else 0), flush=True)
            rows.append(dict(seed=seed, level=a.level, gamma=g, delta=d, what="certified_share_all", value=float(cert.mean())))
            rows.append(dict(seed=seed, level=a.level, gamma=g, delta=d, what="certified_share_caught",
                             value=float(cert[caught].mean()) if caught.any() else 0.0))
        for d in a.deltas:
            fooled = np.zeros(len(X0_np), bool)
            for sl in a.slopes:
                for Xa in attack(model, X0, mask, d, a.steps, a.eot, a.restarts, sl):
                    pa = p_attack(model, Xa, a.check_draws) / a.check_draws
                    fooled |= pa <= 0.5
            succ = float((fooled & caught).sum() / max(caught.sum(), 1))
            viol = int((fooled & cert_at[d]).sum())
            print("   delta %.2f | strong attack: fooled %.3f of caught records | certified AND fooled: %d (must be 0)"
                  % (d, succ, viol), flush=True)
            rows.append(dict(seed=seed, level=a.level, gamma=g, delta=d, what="attack_success_caught", value=succ))
            rows.append(dict(seed=seed, level=a.level, gamma=g, delta=d, what="violations", value=viol))
        SpikeFn.SLOPE = 25.0
        report["gammas"][str(g)] = gres
        pd.DataFrame(rows).to_csv(tag + "_results.csv", index=False)
    json.dump(report, open(tag + "_report.json", "w"))
    print("\nSTEP 5A DONE. Saved %s_results.csv, %s_report.json" % (tag, tag))


if __name__ == "__main__":
    sys.exit(main())
