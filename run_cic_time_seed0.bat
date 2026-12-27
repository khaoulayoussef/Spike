@echo off
REM CIC-IDS2017 TIME split, seed 0, the 3 models again WITH the per-record flags, then the paired test on seeds 0, 1, 2.
REM Run from D:\spk\spikecheck\results with (spk) active:   ..\run_cic_time_seed0.bat   (about 1.5 hours)
REM Seeds 1 and 2 must already have their *_records.csv (run_cic_time_seeds.bat).
set CICDIR=D:\spk\CIC-IDS-2017\GeneratedLabelledFlows\TrafficLabelling
python %~dp0step10_fpr_category.py --model snn  --data cic --cic-dir %CICDIR% --split time --seed 0 --gammas 0.4 --per-cat 100 --fprs .05 --deltas .10 --records
python %~dp0step10_fpr_category.py --model mlpb --data cic --cic-dir %CICDIR% --split time --seed 0 --gammas 0.4 --per-cat 100 --fprs .05 --deltas .10 --records
python %~dp0step10_fpr_category.py --model mlp  --data cic --cic-dir %CICDIR% --split time --seed 0 --sigmas 0.5 --per-cat 100 --fprs .05 --deltas .10 --records
python %~dp0paired_test.py cic L1 x cert_fpr0.05_0.10 _pc100_time 0,1,2
python %~dp0paired_test.py cic L1 x cert_natural_0.10 _pc100_time 0,1,2
