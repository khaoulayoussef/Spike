@echo off
REM SpikeCheck step 12: the Bernoulli MLP (same spikes as the SNN) on NSL-KDD level L1 and on UNSW-NB15 level L2, 3 seeds.
REM Run from D:\spk\spikecheck\results with (spk) active:   ..\run_step12_nsl_L2.bat   (about 1 to 1.5 hours; Ctrl+C is safe)
for %%S in (0 1 2) do (
  python %~dp0step8a_rigor.py --model mlpb --data nsl --level L1 --seed %%S --gammas 0.4 --slopes 25
  python %~dp0step8a_rigor.py --model mlpb --data unsw --level L2 --no-ttl --seed %%S --gammas 0.4 --slopes 25
)
python %~dp0summarize_step8.py
