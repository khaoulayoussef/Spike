"""
SpikeCheck - make the figures of steps 1 and 2 from the two report files.

IN PLAIN WORDS
  Reads step1_report.json and step2_report.json (in the folder where you run it)
  and draws two pictures: fig1_families.png and fig2_validity.png.

RUN (from the folder 'results'):  python ..\\make_charts.py
"""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

r1 = json.load(open("step1_report.json"))
r2 = json.load(open("step2_report.json"))

# ---- Figure 1: how many records of each family (log scale)
fam = ["normal", "DoS", "Probe", "R2L", "U2R"]
tr = [r1["families_train"][f] for f in fam]
te = [r1["families_test"][f] for f in fam]
fig, ax = plt.subplots(figsize=(7, 4))
w = 0.38
xs = range(len(fam))
b1 = ax.bar([x - w / 2 for x in xs], tr, w, label="KDDTrain+ (%d lines)" % r1["rows"]["train"])
b2 = ax.bar([x + w / 2 for x in xs], te, w, label="KDDTest+ (%d lines)" % r1["rows"]["test"])
ax.set_yscale("log")
ax.set_xticks(list(xs))
ax.set_xticklabels(fam)
ax.set_ylabel("number of records (log scale)")
ax.set_title("NSL-KDD: records per family")
for bars in (b1, b2):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() * 1.1, "{:,}".format(int(b.get_height())),
                ha="center", fontsize=7)
ax.legend()
fig.tight_layout()
fig.savefig("fig1_families.png", dpi=150)

# ---- Figure 2: is a record valid before and after project()?
lv = ["L1", "L2", "L3"]
before = [100 * r2["random_attack"][l]["valid_before_project"] for l in lv]
after = [100 * r2["random_attack"][l]["valid_after_project"] for l in lv]
real = [100 * r2["real_records_valid"]["test_" + l] for l in lv]
fig, ax = plt.subplots(figsize=(7, 4))
w = 0.26
xs = range(len(lv))
for off, vals, lab in ((-w, real, "real test records"),
                       (0, before, "randomly changed, before project()"),
                       (w, after, "randomly changed, after project()")):
    bars = ax.bar([x + off for x in xs], vals, w, label=lab)
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, "%.0f%%" % b.get_height(),
                ha="center", fontsize=8)
ax.set_xticks(list(xs))
ax.set_xticklabels(lv)
ax.set_ylim(0, 115)
ax.set_ylabel("records that obey every rule (%)")
ax.set_title("Step 2: the guard is_valid() and the repair project()")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=8, ncol=3, frameon=False)
fig.tight_layout()
fig.savefig("fig2_validity.png", dpi=150)
print("Saved fig1_families.png and fig2_validity.png")
