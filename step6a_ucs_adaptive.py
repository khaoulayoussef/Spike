"""
SpikeCheck - Step 6a: an ADAPTIVE attack on UCS (a rule-based detector), inspired by
  - Wang et al. (arXiv 2512.22522, CVPR 2026): ASSG (adaptive slope of the surrogate) and SA-PGD
    (adaptive, clipped step with normalized momentum), written for spiking networks;
  - Kwon et al. (ICML 2021, ASAM): the idea of measuring things in a scale-free way
    (here: distances to a rule border are measured in the encoder's 0..1 scale, per column).

WHAT THIS DOES (in plain words)
  UCS decides with IF-THEN rules: "if duration is between a and b AND count is between c and d
  THEN attack". A rule either fits or does not: a staircase, no slope, so a gradient is zero
  almost everywhere (exactly the problem Wang describes for spikes).
  Trick (the same as a surrogate gradient): for the attack only, we replace each border test
  "x > a" by a smooth ramp  sigmoid(alpha * (x - a)).  Then "how much do the attack rules
  vote, compared to the normal rules" becomes a smooth number and we can walk downhill.
  alpha (the steepness of the ramp) is the ASSG idea: not fixed, but chosen for every rule border
  and every record as  alpha = omega / (average distance to that border seen so far + 1.5 x its
  spread), so the ramp is never too flat (nothing moves) nor too steep (gradient zero).
  The walk uses the SA-PGD step: normalized momentum, normalized second moment, step clipped.
  Every record is checked with the REAL UCS after the repairs of project() (the same legal-record
  rules as the other steps).

THIS IS A WHITE-BOX ATTACK: the attacker reads the rules (UCS is readable). It is NOT comparable
to the query attack of step 4b without saying so. It is an evaluation tool, not a proof.
Simplifications versus the paper (to verify): sigmoid ramp instead of Atan; step schedule is a
cosine decay, not the APGD schedule; M0 starts from the first distance, not from 1.0.

HOW TO RUN (in the 'results' folder, after steps 3b and 4, with (spk) active):
      python ..\\step6a_ucs_adaptive.py --seed 0
  Quick check:  python ..\\step6a_ucs_adaptive.py --smoke
  Saves: step6a_s<seed>_results.csv, step6a_s<seed>_report.json
"""
import argparse
import json
import pickle
import sys
import time

import numpy as np
import pandas as pd
import torch

from step2_project_is_valid import (CATEGORICAL, FEATURES, allowed_to_change, load_nslkdd,
                                    project)
from step3_train_models import LOG_COLS, NUMERIC, Encoder, find_file
from step3b_train_ucs import ucs_features
from testsplit import half_split

torch.set_default_dtype(torch.float64)


# ----------------------------------------------------------------- rules -> tensors
class SoftUCS:
    """The rules of a trained UCS as tensors, with a hard vote (like UCS) and a soft vote."""

    def __init__(self, ucs, enc, train_df):
        fd = ucs.env.formatData
        self.classes = [int(c) for c in fd.phenotypeList]
        cw = fd.classPredictionWeights
        pop = ucs.population.popSet
        self.R = len(pop)
        self.w = np.array([c.fitness * c.numerosity * cw[c.phenotype] for c in pop], dtype=np.float64)
        self.cls = np.array([int(c.phenotype) for c in pop])
        span = np.where(enc.hi > enc.lo, enc.hi - enc.lo, 1.0)
        self.enc = enc
        soft_r, soft_z, soft_lo, soft_hi = [], [], [], []
        fixed = []                                # (rule, feature index k, kind, cond) kept as in the original record
        for r, c in enumerate(pop):
            for k, cond in zip(c.specifiedAttList, c.condition):
                name = FEATURES[k]
                continuous = bool(fd.attributeInfoType[k])
                if continuous and name in NUMERIC:
                    zi = NUMERIC.index(name)

                    def fwd(b):
                        if name in LOG_COLS:
                            if b <= -1.0:       # below the whole domain of log1p: far to the left
                                return -1e6
                            v = np.log1p(b)
                        else:
                            v = b
                        return (v - enc.lo[zi]) / span[zi]
                    soft_r.append(r)
                    soft_z.append(zi)
                    soft_lo.append(fwd(cond[0]))
                    soft_hi.append(fwd(cond[1]))
                else:
                    fixed.append((r, k, continuous, cond))
        self.soft_r = torch.tensor(soft_r, dtype=torch.long)
        self.soft_z = torch.tensor(soft_z, dtype=torch.long)
        self.soft_lo = torch.tensor(soft_lo, dtype=torch.float64)
        self.soft_hi = torch.tensor(soft_hi, dtype=torch.float64)
        self.fixed = fixed
        self.P = len(soft_r)
        self.wt = torch.tensor(self.w, dtype=torch.float64)
        self.is_att = torch.tensor(self.cls == 1)
        self.train_df = train_df

    def fixed_match(self, df):
        """(n, R) 1.0 where every attribute that the attacker cannot move in z-space fits the original record."""
        X = ucs_features(df, self.train_df)
        ok = np.ones((len(df), self.R), dtype=bool)
        for r, k, continuous, cond in self.fixed:
            v = X[:, k]
            if continuous:
                ok[:, r] &= (cond[0] < v) & (v < cond[1])
            else:
                ok[:, r] &= (v == cond)
        return torch.tensor(ok, dtype=torch.float64)

    def votes(self, m):
        """m: (n, R) membership (hard 0/1 or soft). Returns attack vote and normal vote."""
        wm = m * self.wt
        return wm[:, self.is_att].sum(1), wm[:, ~self.is_att].sum(1)

    def hard_attack(self, z, fixed_ok):
        u_lo = z[:, self.soft_z] - self.soft_lo
        u_hi = self.soft_hi - z[:, self.soft_z]
        viol = ((u_lo <= 0) | (u_hi <= 0)).double()
        cnt = torch.zeros(z.shape[0], self.R, dtype=torch.float64).index_add_(1, self.soft_r, viol)
        m = fixed_ok * (cnt == 0).double()
        a, n = self.votes(m)
        # no rule fits: counted as "still an attack" (conservative); a tie goes to attack
        return (a >= n) | ((a + n) == 0)

    def soft_margin(self, z, fixed_ok, alpha_lo, alpha_hi):
        u_lo = z[:, self.soft_z] - self.soft_lo
        u_hi = self.soft_hi - z[:, self.soft_z]
        ls = torch.nn.functional.logsigmoid(alpha_lo * u_lo) + torch.nn.functional.logsigmoid(alpha_hi * u_hi)
        logm = torch.zeros(z.shape[0], self.R, dtype=torch.float64).index_add_(1, self.soft_r, ls)
        m = fixed_ok * torch.exp(logm)
        a, n = self.votes(m)
        return (a - n) / (a + n + 1e-9), u_lo, u_hi


# ------------------------------------------------------------------- the attack
def run_attack(soft, z0, fixed_ok, mask, eps, steps, variant, omega, gamma, alpha_fixed, b1=0.9, b2=0.9,
               bm=0.5, bv=0.8, xi=1e-8, z_start=None):
    """variant: assg_sapgd | fixed_sapgd | assg_sign. Returns (first fooling iterate or last, fooled flag,
    gradient-alive share at step 0)."""
    n, d = z0.shape
    z = (z0 if z_start is None else z_start).clone()
    box_lo = torch.clamp(z0 - eps, 0, 1)
    box_hi = torch.clamp(z0 + eps, 0, 1)
    P = soft.P
    Mema = Dema = None
    mom = torch.zeros(n, d)
    sec = torch.zeros(n, d)
    best = z.clone()
    fooled = torch.zeros(n, dtype=torch.bool)
    alive0 = None
    for k in range(steps):
        with torch.no_grad():
            u_lo = z[:, soft.soft_z] - soft.soft_lo
            u_hi = soft.soft_hi - z[:, soft.soft_z]
            au = torch.cat([u_lo.abs(), u_hi.abs()], 1)
            if variant.startswith("assg"):
                if Mema is None:
                    Mema = au.clone()
                    Dema = torch.zeros_like(au)
                else:
                    Mema = b1 * Mema + (1 - b1) * au
                    Dema = b2 * Dema + (1 - b2) * (au - Mema).abs()
                alpha = omega / (Mema + gamma * Dema + 1e-6)
            else:
                alpha = torch.full_like(au, alpha_fixed)
        a_lo, a_hi = alpha[:, :P], alpha[:, P:]
        zz = z.clone().requires_grad_(True)
        marg, _, _ = soft.soft_margin(zz, fixed_ok, a_lo, a_hi)
        marg.sum().backward()
        g = zz.grad * mask
        if k == 0:
            alive0 = float((g.abs().sum(1) > 1e-12).float().mean())
        with torch.no_grad():
            hard = soft.hard_attack(z, fixed_ok)
            newly = (~hard) & (~fooled)
            best[newly] = z[newly]
            fooled |= ~hard
            eta = eps * (0.01 + 0.49 * 0.5 * (1 + np.cos(np.pi * k / max(steps - 1, 1))))
            if variant == "assg_sign":
                step = eta * torch.sign(g)
            else:
                gn = g / (g.abs().sum(1, keepdim=True) + xi)
                g2 = g ** 2
                g2n = g2 / (g2.sum(1, keepdim=True) + xi)
                mom = bm * mom + gn
                sec = bv * sec + g2n
                step = torch.clamp(mom / (sec.sqrt() + xi) * eta, -eta, eta)
            z = torch.minimum(torch.maximum(z - step, box_lo), box_hi)
            z = torch.where(mask > 0, z, z0)
    with torch.no_grad():
        hard = soft.hard_attack(z, fixed_ok)
        newly = (~hard) & (~fooled)
        best[newly] = z[newly]
        fooled |= ~hard
        best[~fooled] = z[~fooled]
    return best.numpy(), fooled.numpy(), alive0


def run_with_restarts(soft, z0, fixed_ok, mask, eps, steps, variant, omega, gamma, alpha_fixed, restarts, gen):
    """Restart 0 starts at the original record; the others start at a random corner of the box
    (same idea as the random starts of APGD). A record counts as fooled if any restart fooled it."""
    best = z0.numpy().copy()
    fooled = np.zeros(len(z0), dtype=bool)
    alive = None
    for r in range(restarts):
        if r == 0:
            zs = None
        else:
            corner = eps * torch.sign(torch.tensor(gen.uniform(-1, 1, size=z0.shape)))
            zs = torch.clamp(z0 + corner * mask, 0, 1)
        Z, f, al = run_attack(soft, z0, fixed_ok, mask, eps, steps, variant, omega, gamma, alpha_fixed, z_start=zs)
        if alive is None:
            alive = al
        new = f & ~fooled
        best[new] = Z[new]
        fooled |= f
    return best, fooled, alive


def decode_and_check(ucs, enc, train_df, df0, X0, Z, level):
    """z (n,38 numeric part) -> raw table -> project() -> REAL UCS prediction. Returns predictions."""
    nn_ = len(NUMERIC)
    X = X0.copy()
    X[:, :nn_] = Z
    num = enc.inverse_numeric(X[:, :nn_])
    moved = np.abs(X[:, :nn_] - X0[:, :nn_]) > 1e-9
    base = df0.reset_index(drop=True)
    adv = base.copy()
    adv[NUMERIC] = np.where(moved, num, base[NUMERIC].to_numpy(float))
    fin = adv if level == "L0" else project(adv, base, level)
    if level != "L0":
        for c in base.columns:
            if c not in fin.columns:
                fin[c] = base[c].to_numpy()
    return np.asarray(ucs.predict(ucs_features(fin, train_df))).astype(int)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-records", type=int, default=300)
    ap.add_argument("--eps", type=float, nargs="+", default=[0.1, 0.2, 0.4])
    ap.add_argument("--levels", nargs="+", default=["L0", "L1", "L2", "L3"])
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--A", type=float, default=0.87, help="vanishing degree cap of ASSG (Wang: 0.82-0.90)")
    ap.add_argument("--gamma", type=float, default=1.5)
    ap.add_argument("--alpha-fixed", type=float, default=20.0, help="steepness of the fixed-ramp control")
    ap.add_argument("--restarts", type=int, default=5)
    ap.add_argument("--random-queries", type=int, default=100)
    ap.add_argument("--model", default=None)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        a.n_records, a.eps, a.levels, a.steps, a.random_queries, a.restarts = 40, [0.4], ["L0", "L2"], 15, 20, 3
    torch.manual_seed(a.seed)
    path = a.model or "models/ucs_seed%d.pkl" % a.seed
    ucs = pickle.load(open(path, "rb"))
    train_df = load_nslkdd(find_file("KDDTrain+.txt"))
    test_df = load_nslkdd(find_file("KDDTest+.txt"))
    if a.smoke:
        train_df = train_df.sample(8000, random_state=0).reset_index(drop=True)
        test_df = test_df.sample(3000, random_state=0).reset_index(drop=True)
    enc = Encoder().fit(train_df)
    half1 = half_split(test_df["label"].to_numpy())
    y = (test_df["label"] != "normal").to_numpy()
    pool = np.where((~half1) & y)[0]
    rng = np.random.default_rng(a.seed)
    idx = np.sort(rng.choice(pool, min(a.n_records, len(pool)), replace=False))
    df0 = test_df.iloc[idx].reset_index(drop=True)
    pred0 = np.asarray(ucs.predict(ucs_features(df0, train_df))).astype(int)
    df0 = df0.iloc[np.where(pred0 == 1)[0]].reset_index(drop=True)
    X0 = enc.transform(df0)
    n = len(df0)
    soft = SoftUCS(ucs, enc, train_df)
    fixed_ok = soft.fixed_match(df0)
    z0 = torch.tensor(X0[:, :len(NUMERIC)], dtype=torch.float64)
    omega = float(np.log((1 + a.A) / (1 - a.A)))
    print("UCS rules: %d  soft border pairs: %d  | records caught before the attack: %d | omega = %.3f" % (
        soft.R, soft.P, n, omega))
    # sanity: our hard vote must give the same answer as the real UCS on the original records
    h0 = soft.hard_attack(z0, fixed_ok).numpy()
    print("Check: our copy of the vote says 'attack' for %.1f%% of these records (real UCS: 100%%; "
          "the gap is rounding / ties / records with no matching rule)" % (100 * h0.mean()))
    read_cols = set()
    for c in ucs.population.popSet:
        for k in c.specifiedAttList:
            read_cols.add(FEATURES[k])
    rows = []
    t0 = time.time()
    for level in a.levels:
        allowed = NUMERIC if level == "L0" else [c for c in allowed_to_change(level) if c in NUMERIC]
        cols = [c for c in allowed if c in read_cols]
        if not cols:
            print("%s: no movable column is read by a rule" % level)
            continue
        mask = torch.zeros(len(NUMERIC))
        mask[[NUMERIC.index(c) for c in cols]] = 1.0
        for eps in a.eps:
            line = []
            for variant in ["assg_sapgd", "fixed_sapgd", "assg_sign"]:
                Z, fz, alive = run_with_restarts(soft, z0, fixed_ok, mask, eps, a.steps, variant, omega, a.gamma,
                                                 a.alpha_fixed, a.restarts, rng)
                p = decode_and_check(ucs, enc, train_df, df0, X0, Z, level)
                real = float((p == 0).mean())
                rows.append({"level": level, "eps": eps, "method": variant, "n_columns": len(cols),
                             "success_in_z": float(fz.mean()), "success_real_ucs": real,
                             "gradient_alive_at_step0": alive})
                line.append("%s z %.2f real %.2f (grad alive %.0f%%)" % (variant, fz.mean(), real, 100 * alive))
            # control: random corners / uniform draws in the same box on the same columns (black box)
            Q = a.random_queries
            rep = np.repeat(np.arange(n), Q)
            noise = rng.uniform(-eps, eps, size=(n * Q, len(NUMERIC)))
            corner = eps * np.sign(rng.uniform(-1, 1, size=(n * Q, len(NUMERIC))))
            is_c = (np.tile(np.arange(Q), n) % 2 == 0)[:, None]
            Zr = np.clip(X0[rep][:, :len(NUMERIC)] + np.where(is_c, corner, noise) * mask.numpy(), 0, 1)
            pr = decode_and_check(ucs, enc, train_df, df0.iloc[rep].reset_index(drop=True), X0[rep], Zr, level)
            rs = float((pr.reshape(n, Q) == 0).any(1).mean())
            rows.append({"level": level, "eps": eps, "method": "random_%dq" % Q, "n_columns": len(cols),
                         "success_in_z": None, "success_real_ucs": rs, "gradient_alive_at_step0": None})
            line.append("random %dq real %.2f" % (Q, rs))
            print("%s eps %.2f (%d cols): %s   [%.0f s]" % (level, eps, len(cols), " | ".join(line),
                                                          time.time() - t0), flush=True)
    pd.DataFrame(rows).to_csv("step6a_s%d_results.csv" % a.seed, index=False)
    json.dump({"settings": vars(a), "n_records": int(n), "omega": omega, "rows": rows},
              open("step6a_s%d_report.json" % a.seed, "w"))
    print("\nSTEP 6A DONE. Saved step6a_s%d_results.csv, step6a_s%d_report.json" % (a.seed, a.seed))
    print("Reading: success = share of the %d records UCS caught that now pass as normal, checked by the REAL UCS "
          "after project(). White box (rules read). A high number says UCS is easy to fool inside that box, "
          "a low number says only that THIS attack failed." % n)


if __name__ == "__main__":
    sys.exit(main())
