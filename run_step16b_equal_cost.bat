@echo off
REM Run from D:\spk\spikecheck\results with (spk) active:   ..\run_step16b_equal_cost.bat          (smoke test: ..\run_step16b_equal_cost.bat smoke)
REM Idea 3, equal-cost test: per-column noise against one sigma for all columns, UNSW L1 no-ttl, seeds 0 1 2. About 30 to 60 minutes.
set EXTRA=
set SEEDS=0 1 2
if "%1"=="smoke" (set EXTRA=--smoke) ^& (set SEEDS=0)
for %%S in (%SEEDS%) do (
  python %~dp0step16b_equal_cost.py --seed %%S %EXTRA%
)
