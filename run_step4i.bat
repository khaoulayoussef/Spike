@echo off
cd /d D:\spk\spikecheck\results
call D:\spk\Scripts\activate.bat
python ..\step4i_spread_and_masking.py --seed 0
