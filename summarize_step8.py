"""
SpikeCheck: combine the step8a results of several seeds into one table (mean, spread over seeds, worst seed),
ready to copy into the article.   Run (folder results):  python ..\\summarize_step8.py
Writes SUMMARY_step8.csv and prints the table.
"""
import glob
import pandas as pd

files = sorted(glob.glob("step8a_*_results.csv"))
if not files:
    raise SystemExit("no step8a_*_results.csv here (run the step 8a lines first, from the results folder)")
import re
def variant(f):
    h = re.search(r"_h(\d+)", f); t = re.search(r"_T(\d+)", f)
    l = re.search(r"_lr(\d+(?:\.\d+)?(?:e-?\d+)?)_", f); e = re.search(r"_ep(\d+)", f); d = re.search(r"_d(\d+)_", f)
    return (("h%s" % h.group(1) if h else "h128") + "_" + ("T%s" % t.group(1) if t else "T20")
            + ("_lr%s" % l.group(1) if l else "") + ("_ep%s" % e.group(1) if e else "") + ("_d%s" % d.group(1) if d else ""))
df = pd.concat([pd.read_csv(f).assign(file=f, variant=variant(f)) for f in files], ignore_index=True)
keys = ["model", "data", "level", "variant", "noise", "delta", "what"]
g = df.groupby(keys)["value"]
out = g.agg(["count", "mean", "std", "min", "max"]).reset_index()
out["mean_ci_lo"] = df.groupby(keys)["ci_lo"].mean().values   # average Wilson interval of one seed
out["mean_ci_hi"] = df.groupby(keys)["ci_hi"].mean().values
out.to_csv("SUMMARY_step8.csv", index=False)
show = out[out["what"].isin(["acc_half1", "false_alarm_half1", "certified_share_all", "certified_share_all_tvrule",
                             "fooled_share_caught", "violations"])]
pd.set_option("display.width", 200, "display.max_rows", 500)
print(show.to_string(index=False, float_format=lambda v: "%.3f" % v))
print("\nviolations (certified AND fooled), total over all runs:", int(df[df["what"] == "violations"]["value"].sum()), "(must be 0)")
