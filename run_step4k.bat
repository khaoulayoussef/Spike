@echo off
cd /d D:\spk\spikecheck\results
call D:\spk\Scripts\activate.bat
python ..\step4k_spikecert.py --seed 0
