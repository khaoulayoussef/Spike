"""
Rigorous Neyman-Pearson (NP) certificate for Bernoulli rate coding (SpikeCheck idea 2, journal version).

SETTING
  A record x has k movable columns. The smoothed classifier sees, for column j, T independent Bernoulli(p_j) spikes,
  p_j = gamma + (1-2*gamma)*x_j. A disguise moves column j inside [x_j-delta, x_j+delta] (clipped to 0..1), which gives
  q_j in [qL_j, qR_j]. The classifier is ANY function f of the spike pattern. We know P(f = attack) >= pA (lower bound from
  the draws). We want a lower bound of Q(f = attack) valid for every f and every disguise.
RESULT USED
  For one fixed Q the exact worst case over f is the NP value:  take the atoms with the smallest likelihood ratio
  L = log dQ/dP until their P-mass reaches pA; the Q-mass of those atoms is the bound.
  Over the box of disguises: for each column only the two end points qL, qR matter (a q between p and an end point is a
  mixture  lam*Q_end + (1-lam)*P, i.e. a garbling of the end-point experiment, and garbling can only raise the NP value).
  Between the two end points, if one experiment (P_j,Q_j) is more informative than the other (Blackwell: its lower ROC
  envelope is below the other's everywhere) that end point is the worst case for column j. Columns where neither dominates
  ("incomparable") are enumerated (2 choices each). More than max_inc incomparable columns: return None.
EXACT COMPUTATION WITH ROUNDING THAT KEEPS THE BOUND VALID
  L is a sum over columns of T-draw terms. Each column term is rounded DOWN to a multiple of h, so L' <= L and the bound
  computed with L' is a lower bound of the true NP value (Q(A) = E_P[e^L 1_A] >= E_P[e^L' 1_A]). The lattice convolution is exact.
"""
import numpy as np
from scipy.stats import binom


def _lower_env_points(p, q):
    pts = sorted({(0.0, 0.0), (p, q), (1 - p, 1 - q), (1.0, 1.0)})
    hull = []
    for pt in pts:                                   # lower convex envelope (monotone chain)
        while len(hull) >= 2 and (hull[-1][0] - hull[-2][0]) * (pt[1] - hull[-2][1]) - (hull[-1][1] - hull[-2][1]) * (pt[0] - hull[-2][0]) <= 1e-15:
            hull.pop()
        hull.append(pt)
    return hull


def _env(hull, u):
    xs = [a for a, _ in hull]; ys = [b for _, b in hull]
    return float(np.interp(u, xs, ys))


def dominates(p, q1, q2, tol=1e-12):
    """True if experiment (Ber(p) vs Ber(q1)) is at least as informative as (Ber(p) vs Ber(q2))."""
    h1, h2 = _lower_env_points(p, q1), _lower_env_points(p, q2)
    us = sorted({a for a, _ in h1} | {a for a, _ in h2})
    return all(_env(h1, u) <= _env(h2, u) + tol for u in us)


def worst_ends(p, qL, qR):
    """per column: 'L', 'R' (that end is the worst case) or 'B' (incomparable: try both)"""
    out = []
    for pj, a, b in zip(p, qL, qR):
        dl, dr = dominates(pj, a, b), dominates(pj, b, a)
        out.append("L" if dl and not dr else "R" if dr and not dl else "L" if dl and dr else "B")
    return out


def _column_atoms(p, q, T, h):
    n = np.arange(T + 1)
    pm = binom.pmf(n, T, p)
    L = n * np.log(q / p) + (T - n) * np.log((1 - q) / (1 - p))
    return pm, np.floor(L / h + 1e-12).astype(np.int64)


def np_value(p, q, T, pA, h=5e-4):
    """rigorous lower bound of min{ Q(A) : P(A) >= pA } for product Bernoulli(p_j)^T vs Bernoulli(q_j)^T"""
    arr = np.array([1.0]); off = 0
    for pj, qj in zip(p, q):
        if abs(qj - pj) < 1e-15:
            continue                                   # identical column: no information
        pm, idx = _column_atoms(pj, qj, T, h)
        lo, hi = idx.min(), idx.max()
        new = np.zeros(len(arr) + (hi - lo))
        for m_, i_ in zip(pm, idx):
            s = i_ - lo
            new[s:s + len(arr)] += m_ * arr
        arr, off = new, off + lo
    Lp = (off + np.arange(len(arr))) * h
    c = np.cumsum(arr)
    k = int(np.searchsorted(c, pA - 1e-15))            # first lattice point where cumulative P-mass reaches pA
    k = min(k, len(arr) - 1)
    below = c[k - 1] if k > 0 else 0.0
    qmass = float(np.sum(arr[:k] * np.exp(Lp[:k])) + (pA - below) * np.exp(Lp[k]))
    return qmass


def np_bound_box(x, gamma, delta, T, pA, h=5e-4, max_inc=8):
    """rigorous lower bound of Q(attack) over every disguise in the box; None if too many incomparable columns"""
    x = np.asarray(x, float)
    p = gamma + (1 - 2 * gamma) * x
    qL = gamma + (1 - 2 * gamma) * np.clip(x - delta, 0, 1)
    qR = gamma + (1 - 2 * gamma) * np.clip(x + delta, 0, 1)
    side = worst_ends(p, qL, qR)
    inc = [j for j, s in enumerate(side) if s == "B"]
    if len(inc) > max_inc:
        return None, len(inc)
    best = 1.0
    for mask in range(2 ** len(inc)):
        q = np.where(np.array([s == "R" for s in side]), qR, qL)
        for b, j in enumerate(inc):
            q[j] = qR[j] if (mask >> b) & 1 else qL[j]
        best = min(best, np_value(p, q, T, pA, h))
    return best, len(inc)


# ---------------------------------------------------------------------------------------------------------------
# Relaxation that needs NO enumeration of signs: replace each column by the "join" experiment, the least informative
# experiment that is at least as informative as BOTH end points (its lower ROC envelope is the lower convex hull of
# the union of the two envelopes). The product of join experiments dominates the product of any choice of end points,
# so its NP value is <= the true worst case: a rigorous (slightly conservative) lower bound.
# ---------------------------------------------------------------------------------------------------------------
from scipy.special import gammaln


def _join_atoms(p, qL, qR):
    pts = sorted({(0.0, 0.0), (1.0, 1.0), (p, qL), (1 - p, 1 - qL), (p, qR), (1 - p, 1 - qR)})
    hull = []
    for pt in pts:
        while len(hull) >= 2 and (hull[-1][0] - hull[-2][0]) * (pt[1] - hull[-2][1]) - (hull[-1][1] - hull[-2][1]) * (pt[0] - hull[-2][0]) <= 1e-15:
            hull.pop()
        hull.append(pt)
    P = np.array([hull[i + 1][0] - hull[i][0] for i in range(len(hull) - 1)])
    Q = np.array([hull[i + 1][1] - hull[i][1] for i in range(len(hull) - 1)])
    keep = P > 1e-15
    return P[keep], np.maximum(Q[keep], 1e-300)


def _multinomial_atoms(P, Q, T, h):
    m = len(P)
    comps = [c for c in np.ndindex(*(T + 1,) * (m - 1)) if sum(c) <= T] if m > 1 else [()]
    ns = np.array([list(c) + [T - sum(c)] for c in comps], dtype=float)           # counts per atom
    logm = gammaln(T + 1) - gammaln(ns + 1).sum(1) + (ns * np.log(P)).sum(1)
    L = (ns * np.log(Q / P)).sum(1)
    return np.exp(logm), np.floor(L / h + 1e-12).astype(np.int64)


def np_value_join(x, gamma, delta, T, pA, h=1e-3):
    x = np.asarray(x, float)
    p = gamma + (1 - 2 * gamma) * x
    qL = gamma + (1 - 2 * gamma) * np.clip(x - delta, 0, 1)
    qR = gamma + (1 - 2 * gamma) * np.clip(x + delta, 0, 1)
    arr = np.array([1.0]); off = 0
    for pj, a, b in zip(p, qL, qR):
        P, Q = _join_atoms(pj, a, b)
        if len(P) == 1 and abs(Q[0] - P[0]) < 1e-12:
            continue
        pm, idx = _multinomial_atoms(P, Q, T, h)
        lo, hi = idx.min(), idx.max()
        new = np.zeros(len(arr) + (hi - lo))
        order = np.argsort(idx)
        # accumulate masses per lattice offset first (many atoms share an offset) to keep the loop short
        uniq, inv = np.unique(idx - lo, return_inverse=True)
        w = np.bincount(inv, weights=pm)
        for s, m_ in zip(uniq, w):
            new[s:s + len(arr)] += m_ * arr
        arr, off = new, off + lo
    Lp = (off + np.arange(len(arr))) * h
    c = np.cumsum(arr)
    k = min(int(np.searchsorted(c, pA - 1e-15)), len(arr) - 1)
    below = c[k - 1] if k > 0 else 0.0
    return float(np.sum(arr[:k] * np.exp(Lp[:k])) + (pA - below) * np.exp(Lp[k]))
