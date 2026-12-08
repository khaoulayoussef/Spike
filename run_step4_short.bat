@echo off
cd /d D:\spk\spikecheck\results
call D:\spk\Scripts\activate
python ..\step4_attacks.py --seeds 0 --max-attacks 1500 --no-ucs
pause
