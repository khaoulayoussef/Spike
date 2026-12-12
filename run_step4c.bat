@echo off
cd /d D:\spk\spikecheck\results
call D:\spk\Scripts\activate
python ..\step4c_snn_strong.py --n 600 --seeds 0 --settings B
pause
