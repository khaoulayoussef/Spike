@echo off
REM Run from D:\spk\spikecheck\results with (spk) active:   ..\run_step15_drift_cic.bat          (smoke test: ..\run_step15_drift_cic.bat smoke)
REM Drift on the CIC-IDS2017 time split: NEAR vs FAR half of the test period, 3 models, seeds 0 1 2. About 4 to 5 hours.
set CICDIR=D:\spk\CIC-IDS-2017\GeneratedLabelledFlows\TrafficLabelling
set EXTRA=
set SEEDS=0 1 2
if "%1"=="smoke" (set EXTRA=--smoke) & (set SEEDS=0)
for %%S in (%SEEDS%) do (
  python %~dp0step15_drift_cic.py --model snn  --cic-dir %CICDIR% --seed %%S --gammas 0.4 %EXTRA%
  python %~dp0step15_drift_cic.py --model mlpb --cic-dir %CICDIR% --seed %%S --gammas 0.4 %EXTRA%
  python %~dp0step15_drift_cic.py --model mlp  --cic-dir %CICDIR% --seed %%S --sigmas 0.5 %EXTRA%
)
