@echo off
REM Step 6a: adaptive white-box attack on UCS (ASSG + SA-PGD idea). Run from D:\spk\spikecheck\results with (spk) active.
REM Needs models\ucs_seed0.pkl from step 3b (already there).
python ..\step6a_ucs_adaptive.py --seed 0
