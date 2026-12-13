@echo off
cd /d D:\spk\spikecheck\results
call D:\spk\Scripts\activate.bat
python ..\step4h_mechanism.py --seed 0
