@echo off
REM Run from D:\spk\spikecheck\results with (spk) active:   ..\run_step17_np.bat          (smoke test: ..\run_step17_np.bat smoke)
REM Idea 2: tighter Neyman-Pearson certificate against the paper TV certificate. snn and mlpb, UNSW L1 no-ttl, seeds 0 1 2. About 30 to 60 minutes.
set EXTRA=
set SEEDS=0 1 2
if "%1"=="smoke" (set EXTRA=--smoke) ^& (set SEEDS=0)
for %%S in (%SEEDS%) do (
  python %~dp0step17_np_certificate.py --model snn  --seed %%S %EXTRA%
  python %~dp0step17_np_certificate.py --model mlpb --seed %%S %EXTRA%
)
