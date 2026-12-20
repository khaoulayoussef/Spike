"""Evidence for the TTL claim: how well do the three TTL columns alone separate normal from attack on UNSW-NB15?
Run (folder results): python ..\\ttl_check.py"""
import numpy as np, pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from step5a_unsw_spikecert import load_unsw
tr = load_unsw("UNSW_NB15_training-set.csv"); te = load_unsw("UNSW_NB15_testing-set.csv")
for name, cols in [("sttl only", ["sttl"]), ("sttl+dttl+ct_state_ttl", ["sttl", "dttl", "ct_state_ttl"])]:
    m = DecisionTreeClassifier(max_depth=3, random_state=0).fit(tr[cols], tr["label"])
    p = m.predict(te[cols]); y = te["label"].to_numpy()
    print("%-24s depth-3 tree: accuracy %.3f, detection %.3f, false alarms %.3f"
          % (name, (p == y).mean(), p[y == 1].mean(), p[y == 0].mean()))
