@echo off
REM Run from D:\spk\spikecheck\results with (spk) active:   ..\run_step18_np_safety.bat          (smoke test: ..\run_step18_np_safety.bat smoke)
REM Safety test of the NP certificate (PGD+EOT inside the box): certified AND fooled must be 0. UNSW L1 no-ttl, seeds 0 1 2, snn and mlpb.
set EXTRA=
set SEEDS=0 1 2
if "%1"=="smoke" (set EXTRA=--smoke) ^& (set SEEDS=0)
for %%S in (%SEEDS%) do (
  python %~dp0step18_np_safety.py --model snn  --seed %%S %EXTRA%
  python %~dp0step18_np_safety.py --model mlpb --seed %%S %EXTRA%
)
