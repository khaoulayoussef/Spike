"""
SpikeCheck - the two halves of KDDTest+.

WHY (in plain words)
  To pair the models (make them equally accurate) we look at accuracy on the test
  file. If we then attacked the same records, a reviewer could say: "you chose your
  models on the very data you attack". So KDDTest+ is cut in two halves, once and for
  all, with a fixed number:
     half 1 = used ONLY to pair the models (choose their sizes);
     half 2 = used ONLY for the attacks.
  The cut keeps the same share of each kind of record in both halves (normal, DoS,
  Probe, R2L, U2R), so both halves look alike.
"""
import numpy as np

from step1_data_checks import family

SPLIT_SEED = 2026


def half_split(labels):
    """labels: the 'label' column of KDDTest+ (names of attacks, 'normal').
    Returns a True/False array: True = half 1 (pairing), False = half 2 (attacks)."""
    fam = np.array([family(l) for l in labels])
    rng = np.random.default_rng(SPLIT_SEED)
    half1 = np.zeros(len(fam), dtype=bool)
    for f in sorted(set(fam)):
        idx = np.where(fam == f)[0]
        idx = idx[rng.permutation(len(idx))]
        half1[idx[: (len(idx) + 1) // 2]] = True
    return half1
