@echo off
REM Step 14: strong attack (PGD+EOT) on CIC-IDS2017, TIME split, seed 0, 3 models. Run from D:\spk\spikecheck\results with (spk) active:   ..\run_step14_pgd_cic.bat
REM A smoke test first:  ..\run_step14_pgd_cic.bat smoke   (about 5 to 10 minutes). Then the real run takes some hours on the GPU; Ctrl+C is safe.
set CICDIR=D:\spk\CIC-IDS-2017\GeneratedLabelledFlows\TrafficLabelling
set EXTRA=
if "%1"=="smoke" set EXTRA=--smoke
python %~dp0step14_pgd_cic.py --model snn  --data cic --cic-dir %CICDIR% --split time --seed 0 --gammas 0.4 --deltas .10 --n 300 --n-clean 20000 %EXTRA%
python %~dp0step14_pgd_cic.py --model mlpb --data cic --cic-dir %CICDIR% --split time --seed 0 --gammas 0.4 --deltas .10 --n 300 --n-clean 20000 %EXTRA%
python %~dp0step14_pgd_cic.py --model mlp  --data cic --cic-dir %CICDIR% --split time --seed 0 --sigmas 0.5 --deltas .10 --n 300 --n-clean 20000 %EXTRA%
