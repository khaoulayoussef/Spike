@echo off
REM Run from D:\spk\spikecheck\results with (spk) active:   ..\run_cic_time_seeds.bat
REM CIC-IDS2017 time-ordered split, seeds 1 and 2, 3 models, with per-record flags; then the paired test. About 3 hours.
set CICDIR=D:\spk\CIC-IDS-2017\GeneratedLabelledFlows\TrafficLabelling
for %%S in (1 2) do (
  python %~dp0step10_fpr_category.py --model snn  --data cic --cic-dir %CICDIR% --split time --seed %%S --gammas 0.4 --per-cat 100 --fprs .05 --deltas .10 --records
  python %~dp0step10_fpr_category.py --model mlpb --data cic --cic-dir %CICDIR% --split time --seed %%S --gammas 0.4 --per-cat 100 --fprs .05 --deltas .10 --records
  python %~dp0step10_fpr_category.py --model mlp  --data cic --cic-dir %CICDIR% --split time --seed %%S --sigmas 0.5 --per-cat 100 --fprs .05 --deltas .10 --records
)
python %~dp0paired_test.py cic L1 x cert_fpr0.05_0.10 _pc100_time 1,2
python %~dp0paired_test.py cic L1 x cert_natural_0.10 _pc100_time 1,2
