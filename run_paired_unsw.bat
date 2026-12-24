@echo off
REM Run from D:\spk\spikecheck\results with the (spk) environment active:   ..\run_paired_unsw.bat
REM 3 models x 3 seeds on UNSW-NB15 L1, same settings as the paper, plus one 0/1 row per attack record.
for %%S in (0 1 2) do (
  python %~dp0step10_fpr_category.py --model snn  --data unsw --level L1 --no-ttl --seed %%S --gammas 0.4 --deltas .10 --fprs .10 --records
  python %~dp0step10_fpr_category.py --model mlpb --data unsw --level L1 --no-ttl --seed %%S --gammas 0.4 --deltas .10 --fprs .10 --records
  python %~dp0step10_fpr_category.py --model mlp  --data unsw --level L1 --no-ttl --seed %%S --sigmas 0.5 --deltas .10 --fprs .10 --records
)
python %~dp0paired_test.py unsw L1 nottl
