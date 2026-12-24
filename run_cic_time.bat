@echo off
REM Run from D:\spk\spikecheck\results with (spk) active:   ..\run_cic_time.bat
REM Needs the CSV files WITH a Timestamp column: D:\spk\CIC-IDS-2017\TrafficLabelling (from GeneratedLabelledFlows.zip).
REM CIC-IDS2017 original release, TIME split (per category: earliest 60% train, latest 40% test), seed 0, 3 models.
set CICDIR=D:\spk\CIC-IDS-2017\GeneratedLabelledFlows\TrafficLabelling
python %~dp0step10_fpr_category.py --model snn  --data cic --cic-dir %CICDIR% --split time --seed 0 --gammas 0.4 --per-cat 100 --fprs .05 --deltas .10
python %~dp0step10_fpr_category.py --model mlpb --data cic --cic-dir %CICDIR% --split time --seed 0 --gammas 0.4 --per-cat 100 --fprs .05 --deltas .10
python %~dp0step10_fpr_category.py --model mlp  --data cic --cic-dir %CICDIR% --split time --seed 0 --sigmas 0.5 --per-cat 100 --fprs .05 --deltas .10
