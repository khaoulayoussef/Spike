@echo off
REM Run from D:\spk\spikecheck\results with (spk) active:   ..\run_sigma_curve.bat
REM Accuracy / certified share versus noise size: Gaussian MLP at many sigma, Bernoulli (same spikes) at many gamma, seed 0.
for %%G in (0.05 0.1 0.15 0.2 0.25 0.3 0.4 0.5 0.7 1.0) do (
  python %~dp0step10_fpr_category.py --model mlp --data unsw --level L1 --no-ttl --seed 0 --sigmas %%G --deltas .03 .05 .10 --fprs .10
)
for %%G in (0.2 0.25 0.3 0.35 0.4 0.45) do (
  python %~dp0step10_fpr_category.py --model mlpb --data unsw --level L1 --no-ttl --seed 0 --gammas %%G --deltas .03 .05 .10 --fprs .10
  python %~dp0step10_fpr_category.py --model snn  --data unsw --level L1 --no-ttl --seed 0 --gammas %%G --deltas .03 .05 .10 --fprs .10
)
