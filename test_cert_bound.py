"""
SpikeCheck: does the certificate's distance bound really lie ABOVE the exact distance?
We take small cases (m movable columns, T time steps: m*T random bits, at most 2^14 patterns), compute the
EXACT total variation (TV) between the spike patterns of a record and of a disguised record, for many
disguises inside the box, and check  exact TV <= tv_bound(...)  every time.
Run (folder D:\\spk\\spikecheck\\results, (spk) active):   python ..\\test_cert_bound.py
"""
import itertools
import numpy as np
from step4k_spikecert import tv_bound


def pattern_probs(p, T):
    """probability of every pattern of m*T independent bits (p: length m, same for each time step)"""
    q = np.repeat(p, T)
    n = len(q)
    bits = np.array(list(itertools.product([0, 1], repeat=n)), dtype=np.float64)
    return np.prod(np.where(bits == 1, q, 1 - q), axis=1)


rng = np.random.default_rng(0)
worst, bad, n_tests = 0.0, 0, 0
for m, T in [(1, 6), (2, 4), (3, 3), (2, 6), (7, 2)]:
    for _ in range(60):
        gamma = rng.choice([0.0, 0.1, 0.2, 0.4])
        delta = rng.choice([0.01, 0.03, 0.05, 0.1, 0.2])
        x = rng.random(m)
        if rng.random() < 0.3:
            x[rng.integers(m)] = rng.choice([0.0, 1.0])
        p = gamma + (1 - 2 * gamma) * x
        P = pattern_probs(p, T)
        bound = float(tv_bound(x[None, :], gamma, delta, T)[0])
        # many disguises inside the box: corners and random points
        corners = list(itertools.product([-1, 1], repeat=m))
        pts = [np.clip(x + np.array(c) * delta, 0, 1) for c in corners]
        pts += [np.clip(x + rng.uniform(-delta, delta, m), 0, 1) for _ in range(30)]
        for xp in pts:
            Q = pattern_probs(gamma + (1 - 2 * gamma) * xp, T)
            tv = 0.5 * np.abs(P - Q).sum()
            n_tests += 1
            worst = max(worst, tv - bound)
            if tv > bound + 1e-9:
                bad += 1
                print("VIOLATION m=%d T=%d gamma=%.2f delta=%.2f exact %.5f > bound %.5f" % (m, T, gamma, delta, tv, bound))
print("\n%d comparisons | violations: %d | largest (exact - bound): %.6f (must be <= 0)" % (n_tests, bad, worst))
print("RESULT:", "BOUND IS SOUND on these cases" if bad == 0 else "BOUND IS WRONG, DO NOT CLAIM THE CERTIFICATE")
