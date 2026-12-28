"""
SpikeCheck - loader for the CORRECTED CIC-IDS2017 flow files (second modern dataset, reviewer point M7).

WHAT YOU MUST DO FIRST (we cannot download it from here and we did not verify a download address)
  Get the CSV files of a CORRECTED version of CIC-IDS2017 (the re-extraction of Engelen et al., SPW 2021, or a
  later cleaned release; NOT the original MachineLearningCVE files, whose labels and flows have known errors).
  Put ALL the .csv files in one folder, for example  D:\\spk\\cicids2017  and give it with  --cic-dir.
  [VERIFY] the column names printed by this script. The original CICFlowMeter names have spaces ("Flow Duration");
  other releases use other spellings. Names are normalised (lower case, letters and digits only), and the
  movable columns are chosen by those normalised names. If fewer than ~10 are found, send us the printed list.

WHAT IT DOES (plain words)
  1. reads all csv files, strips the column names, finds the label column (a column named "label", any case);
  2. label 0 (normal) = text containing "benign" or "attempted"; everything else = attack (label 1);
     the attack TEXT is kept as the category (DoS Hulk, PortScan, ...);
  3. removes identifier columns (flow id, ips, ports, timestamp), non-numeric columns, rows with NaN/inf,
     exact duplicates, and feature vectors that appear with two different labels;
  4. random stratified split by category: 60% train, 40% test; the test is cut in two halves
     (half 1 = clean metrics, half 2 = attack records) with the same share of every category;
     the train set is capped at --max-train rows (default 300000, random) to keep the SNN fast;
  5. encoding: log1p on columns whose maximum is above 1000 (heavy tails), then min-max fitted on the train set only;
  6. movable columns = sender-side size and timing columns (our assumption, same spirit as UNSW L1):
     flow duration, forward packet counts and lengths, flow bytes/s and packets/s, inter-arrival times,
     packet length statistics, active/idle times. NOT movable: backward-direction statistics, TCP flag counts,
     window sizes, protocol, ports.
  A random split is easier than a time split and may leak near-duplicate flows; say so in the paper.
"""
import glob
import os
import re

import numpy as np
import pandas as pd
import torch

SPLIT_SEED = 2026
ID_PAT = re.compile(r"^(flowid|id|srcip|sourceip|dstip|destinationip|srcport|sourceport|dstport|destinationport|"
                    r"timestamp|simillarhttp|unnamed0)$")
MOVABLE_PAT = re.compile(
    r"^(flowduration|totalfwdpackets?|totallengthoffwdpackets|totalfwdpacketlength|fwdpacketlengthmax|fwdpacketlengthmin|"
    r"fwdpacketlengthmean|fwdpacketlengthstd|flowbytess|flowpacketss|flowiatmean|flowiatstd|flowiatmax|flowiatmin|"
    r"fwdiattotal|fwdiatmean|fwdiatstd|fwdiatmax|fwdiatmin|fwdpacketss|packetlengthmin|packetlengthmax|packetlengthmean|"
    r"packetlengthstd|packetlengthvariance|averagepacketsize|avgfwdsegmentsize|activemean|activestd|activemax|activemin|"
    r"idlemean|idlestd|idlemax|idlemin)$")


def norm(c):
    return re.sub(r"[^a-z0-9]", "", str(c).lower())


def day_key(name):
    """Chronological order of the CIC-IDS2017 files (Mon..Fri, morning before afternoon) from the file name."""
    n = name.lower()
    d = {"monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3, "friday": 4}
    base = next((v for k, v in d.items() if k in n), 5)
    sub = 0.0 if "morning" in n else (0.5 if "portscan" in n else (0.75 if "ddos" in n else 0.25 if "afternoon" in n else 0.0))
    return base + sub


def read_all(folder):
    files = sorted(glob.glob(os.path.join(folder, "**", "*.csv"), recursive=True))
    if not files:
        raise SystemExit("No .csv file found in %s (use --cic-dir)" % folder)
    dirs = sorted(set(os.path.dirname(f) for f in files))
    if len(dirs) > 1:
        print("  !! The csv files are in %d different folders:" % len(dirs))
        for d in dirs:
            print("     %s  (%d files)" % (d, sum(os.path.dirname(f) == d for f in files)))
        raise SystemExit("Two folders may hold two versions of the same files (original and corrected). "
                         "Pass ONE of these folders with --cic-dir, never the parent.")
    parts = []
    for f in files:
        df = pd.read_csv(f, encoding="latin-1", low_memory=False)
        df.columns = [str(c).strip() for c in df.columns]
        df["_trank"] = day_key(os.path.basename(f)) * 1e7 + np.arange(len(df))
        ts = [c for c in df.columns if norm(c) == "timestamp"]
        if ts:
            # CIC-IDS2017 timestamps look like '7/7/2017 8:59' (month/day, 12-hour clock WITHOUT am/pm).
            # The capture runs 8:00-17:00, so an hour from 1 to 7 is an afternoon hour: add 12. [VERIFY]
            t = pd.to_datetime(df[ts[0]], format="mixed", dayfirst=False, errors="coerce")
            hr = t.dt.hour
            t = t + pd.to_timedelta(np.where((hr >= 1) & (hr <= 7), 12, 0), unit="h")
            ok = t.notna().to_numpy()
            print("    Timestamp column found: %d of %d parsed, %s -> %s" % (ok.sum(), len(df), t.min(), t.max()))
            if ok.sum() > 100:
                df["_trank"] = np.where(ok, t.astype("int64").to_numpy() / 1e9, df["_trank"])
                df["_trank"] = df["_trank"].astype(float)
                df["_trank"] += np.arange(len(df)) * 1e-6      # break ties by row order
        parts.append(df)
        print("  read %-52s %8d rows, %d columns" % (os.path.basename(f), len(df), df.shape[1]))
    cols = [set(p.columns) for p in parts]
    if any(c != cols[0] for c in cols):
        print("  !! the files do not all have the same columns; only the common columns are kept")
        common = [c for c in parts[0].columns if all(c in p.columns for p in parts)]
        parts = [p[common] for p in parts]
    return pd.concat(parts, ignore_index=True)


def clean(df):
    lab = [c for c in df.columns if norm(c) == "label"]
    if not lab:
        raise SystemExit("No column named Label. Columns: %s" % list(df.columns)[:15])
    lab = lab[0]
    rank = df["_trank"].to_numpy(dtype=np.float64) if "_trank" in df.columns else np.arange(len(df), dtype=np.float64)
    df = df.drop(columns=["_trank"], errors="ignore")
    cat = df[lab].astype(str).str.strip().str.replace(r"[^\x20-\x7e]", "-", regex=True)
    num = df.drop(columns=[lab])
    num = num[[c for c in num.columns if not ID_PAT.match(norm(c))]]
    num = num.apply(pd.to_numeric, errors="coerce")
    num = num.loc[:, num.notna().any()]
    ok = np.isfinite(num.to_numpy(dtype=np.float64)).all(axis=1)
    num, cat, rank = num[ok].reset_index(drop=True), cat[ok].reset_index(drop=True), rank[ok]
    num = num.loc[:, num.nunique() > 1]                      # constant columns carry nothing
    print("  rows with NaN/inf removed: %d | numeric columns kept: %d" % ((~ok).sum(), num.shape[1]))
    y = (~cat.str.lower().str.contains("benign|attempted")).astype(int).to_numpy()
    key = pd.util.hash_pandas_object(num, index=False).to_numpy()
    d = pd.DataFrame({"k": key, "y": y})
    dup = d.duplicated(["k", "y"]).to_numpy()
    conflict = d.groupby("k")["y"].transform("nunique").to_numpy() > 1
    keep = ~dup & ~conflict
    print("  exact duplicates removed: %d | rows with a feature vector under two labels removed: %d"
          % (dup.sum(), (conflict & ~dup).sum()))
    return num[keep].reset_index(drop=True), cat[keep].reset_index(drop=True), y[keep], rank[keep]


def strat_split(cat, frac, seed):
    rng = np.random.default_rng(seed)
    first = np.zeros(len(cat), bool)
    for c in sorted(set(cat)):
        idx = np.where(cat == c)[0]
        idx = idx[rng.permutation(len(idx))]
        first[idx[: int(round(frac * len(idx)))]] = True
    return first


def time_split(cat, rank, frac):
    """Per category, the EARLIEST frac of the flows (file day order, then row order) go to training, the later ones to test.
    Every category appears on both sides; the test flows always come after the training flows of the same category."""
    first = np.zeros(len(cat), bool)
    for c in sorted(set(cat)):
        idx = np.where(cat == c)[0]
        idx = idx[np.argsort(rank[idx], kind="stable")]
        first[idx[: int(round(frac * len(idx)))]] = True
    return first


class CICEncoder:
    def fit(self, X):
        self.cols = list(X.columns)
        z = X.to_numpy(dtype=np.float64)
        self.logc = (z.max(0) > 1000) & (z.min(0) >= 0)
        z = self._log(z)
        self.lo, self.hi = z.min(0), z.max(0)
        return self

    def _log(self, z):
        z = z.copy()
        z[:, self.logc] = np.log1p(np.maximum(z[:, self.logc], 0))
        return z

    def transform(self, X):
        z = self._log(X.to_numpy(dtype=np.float64))
        span = np.where(self.hi > self.lo, self.hi - self.lo, 1.0)
        return np.clip((z - self.lo) / span, 0, 1).astype(np.float32)

    @property
    def dim(self):
        return len(self.cols)

    def span(self, col):
        i = self.cols.index(col)
        return float(self.hi[i] - self.lo[i])


def load_cic(a, dev):
    seed = a.seed
    print("Reading CIC-IDS2017 from", a.cic_dir)
    X, cat, y, rank = clean(read_all(a.cic_dir))
    if a.smoke:
        sel = np.random.default_rng(0).choice(len(y), min(20000, len(y)), replace=False)
        X, cat, y, rank = X.iloc[sel].reset_index(drop=True), cat.iloc[sel].reset_index(drop=True), y[sel], rank[sel]
    print("  categories:", dict(pd.Series(cat).value_counts()))
    cat = cat.to_numpy()
    if getattr(a, "split", "random") == "time":
        is_tr = time_split(cat, rank, 0.6)
        print("  split: TIME (per category, earliest 60%% train, latest 40%% test). [VERIFY] the row order of the csv files "
              "is assumed chronological; the Spearman values printed above should be close to 1 where a Timestamp exists.")
    else:
        is_tr = strat_split(cat, 0.6, SPLIT_SEED)
    if a.max_train and is_tr.sum() > a.max_train:
        tr_idx = np.where(is_tr)[0]
        keep = np.random.default_rng(SPLIT_SEED).choice(tr_idx, a.max_train, replace=False)
        is_tr = np.zeros(len(y), bool)
        is_tr[keep] = True
    Xtr_df, ytr = X[is_tr].reset_index(drop=True), y[is_tr]
    te_df = X[~is_tr].reset_index(drop=True)
    yte, cte = y[~is_tr], cat[~is_tr]
    enc = CICEncoder().fit(Xtr_df)
    Xall = enc.transform(Xtr_df)
    half1 = strat_split(cte, 0.5, SPLIT_SEED)
    cols = [c for c in enc.cols if MOVABLE_PAT.match(norm(c))]
    if getattr(a, "level", "L1") != "L1":
        print("  (CIC has one level only: L1)")
    cidx = [enc.cols.index(c) for c in cols]
    print("Data cic | inputs %d dimensions | %d movable columns: %s" % (enc.dim, len(cols), ", ".join(cols)))
    if len(cols) < 10:
        print("  [VERIFY] fewer than 10 movable columns found: check the column names printed above")
    rng = np.random.default_rng(seed)
    va_mask = np.zeros(len(ytr), bool)
    for c in (0, 1):
        idx = np.where(ytr == c)[0]
        va_mask[rng.choice(idx, size=int(0.2 * len(idx)), replace=False)] = True
    t = lambda z: torch.tensor(z, device=dev)
    X1_np = enc.transform(te_df[half1].reset_index(drop=True))
    pool = np.where((~half1) & (yte == 1))[0]
    rng2 = np.random.default_rng(seed)
    idx = np.sort(rng2.choice(pool, min(a.n, len(pool)), replace=False))
    X0_np = enc.transform(te_df.iloc[idx].reset_index(drop=True))
    mask = torch.zeros(enc.dim, device=dev)
    mask[cidx] = 1.0
    return dict(Xtr=t(Xall[~va_mask]), ytr=t(ytr[~va_mask].astype(np.int64)), Xva=t(Xall[va_mask]),
                yva=t(ytr[va_mask].astype(np.int64)), X1=t(X1_np), y1_np=yte[half1].astype(np.int64),
                X0=t(X0_np), X0_np=X0_np, mask=mask, cols=cols, cidx=cidx, dim=enc.dim,
                te=te_df, enc=enc, half1=half1, yte=yte, idx=idx, pool=pool, cats=cte, rte=rank[~is_tr])
