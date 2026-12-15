@echo off
cd /d D:\spk\spikecheck
call D:\spk\Scripts\activate.bat
python download_unsw.py
cd /d D:\spk\spikecheck\results
python ..\step5a_unsw_spikecert.py --seed 0 --level L1 --gammas 0.0 0.4
