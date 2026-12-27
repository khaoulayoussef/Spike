@echo off
REM Step 13: random-14 control (rnd14), seeds 1 and 2, 3 models each. Run from D:\spk\spikecheck\results with (spk) active:   ..\run_step13_rnd14_seeds.bat
REM About 1.5 hours. Ctrl+C is safe. Then the paired test on the natural threshold.
for %%S in (1 2) do (
  python %~dp0step11_important_columns.py --model snn  --pick random --seed %%S --gammas 0.4 --deltas .10 --fprs .10 --records
  python %~dp0step11_important_columns.py --model mlpb --pick random --seed %%S --gammas 0.4 --deltas .10 --fprs .10 --records
  python %~dp0step11_important_columns.py --model mlp  --pick random --seed %%S --sigmas 0.5 --deltas .10 --fprs .10 --records
)
python %~dp0paired_test.py unsw L1 nottl cert_natural_0.10 _rnd14 0,1,2
