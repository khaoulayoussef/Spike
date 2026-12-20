"""SpikeCheck - what does the box size delta mean in raw units? (reviewer point M5)
Run from the folder results:   python ..\\delta_raw_units.py
Log columns: a move of delta in the encoded value multiplies (1+raw) by exp(delta*span).
Linear columns: raw changes by delta*span (in the unit of the column)."""
import numpy as np, pandas as pd
from step5a_unsw_spikecert import load_unsw, UEncoder, LOG_COLS, L2_COLS
tr = load_unsw("UNSW_NB15_training-set.csv")
enc = UEncoder(L2_COLS).fit(tr)
rows = []
for c in L2_COLS:
    sp = enc.span(c); log = c in LOG_COLS
    r = {"column": c, "encoding": "log1p+minmax" if log else "minmax", "span": round(sp, 3)}
    for d in (0.03, 0.05, 0.10):
        r["x%.2f" % d if log else "+%.2f" % d] = None
        if log:
            r["delta=%.2f" % d] = "x%.2f" % np.exp(d * sp)
        else:
            r["delta=%.2f" % d] = "+/-%.4g" % (d * sp)
    for k in [k for k in list(r) if k.startswith(("x0", "+0"))]:
        r.pop(k)
    r["median_raw"] = float(np.median(tr[c])); r["max_raw"] = float(tr[c].max())
    rows.append(r)
out = pd.DataFrame(rows)
print(out.to_string(index=False)); out.to_csv("delta_raw_units.csv", index=False)
