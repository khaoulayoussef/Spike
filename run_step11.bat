@echo off
REM SpikeCheck step 11: the attacker can move the 14 MOST IMPORTANT columns (and a random-14 control).
REM Run from D:\spk\spikecheck\results with (spk) active:   ..\run_step11.bat   (about 1.5 to 2 hours; Ctrl+C is safe)
for %%P in (importance random) do (
  python %~dp0step11_important_columns.py --model snn  --pick %%P --seed 0 --gammas 0.4 --deltas .10 --fprs .10 --records
  python %~dp0step11_important_columns.py --model mlpb --pick %%P --seed 0 --gammas 0.4 --deltas .10 --fprs .10 --records
  python %~dp0step11_important_columns.py --model mlp  --pick %%P --seed 0 --sigmas 0.5 --deltas .10 --fprs .10 --records
)
