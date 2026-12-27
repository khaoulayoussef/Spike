"""Prints, for the step 11 runs (imp14 = most important columns, rnd14 = random columns), the line 'ALL' of each results file.
Run from D:\\spk\\spikecheck\\results:  python ..\\show_step11.py"""
import glob
import pandas as pd
rows = []
for f in sorted(glob.glob("step10_*_unsw_L1_s0_nottl_g0.4_*_results.csv") + glob.glob("step10_*_unsw_L1_s0_nottl_s0.5_*_results.csv") + glob.glob("step10_*_unsw_L1_s0_nottl_g0.4_results.csv") + glob.glob("step10_*_unsw_L1_s0_nottl_s0.5_results.csv")):
    d = pd.read_csv(f)
    d = d[(d.category == "ALL") & (d.delta == 0.10)]
    for _, r in d.iterrows():
        rows.append(dict(set=("imp14" if "imp14" in f else "rnd14" if "rnd14" in f else "L1(14 of paper)"), model=r.model, thr=r.thr,
                         false_alarm=round(r.fpr_actual, 3), caught=round(r.caught, 3), certified=round(r.certified, 3)))
out = pd.DataFrame(rows).sort_values(["thr", "set", "model"])
pd.set_option("display.width", 200)
print(out.to_string(index=False))
