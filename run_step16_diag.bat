@echo off
REM Run from D:\spk\spikecheck\results with (spk) active:   ..\run_step16_diag.bat          (smoke test: ..\run_step16_diag.bat smoke)
REM Idea 3 diagnostic: does noise on each movable column matter? UNSW L1 no-ttl, Gaussian MLP sigma 0.5, seeds 0 1 2. About 30 to 60 minutes.
set EXTRA=
set SEEDS=0 1 2
if "%1"=="smoke" (set EXTRA=--smoke) ^& (set SEEDS=0)
for %%S in (%SEEDS%) do (
  python %~dp0step16_column_noise_diag.py --seed %%S %EXTRA%
)
