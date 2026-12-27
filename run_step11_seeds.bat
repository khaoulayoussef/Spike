@echo off
REM Step 11, seeds 1 and 2, most important columns only (3 models each). Run from D:\spk\spikecheck\results with (spk) active.
REM About 1.5 hours. Then the paired test on the natural threshold.
for %%S in (1 2) do (
  python %~dp0step11_important_columns.py --model snn  --pick importance --seed %%S --gammas 0.4 --deltas .10 --fprs .10 --records
  python %~dp0step11_important_columns.py --model mlpb --pick importance --seed %%S --gammas 0.4 --deltas .10 --fprs .10 --records
  python %~dp0step11_important_columns.py --model mlp  --pick importance --seed %%S --sigmas 0.5 --deltas .10 --fprs .10 --records
)
python %~dp0paired_test.py unsw L1 nottl cert_natural_0.10 _imp14 0,1,2
