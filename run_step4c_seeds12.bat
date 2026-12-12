@echo off
cd /d D:\spk\spikecheck\results
call D:\spk\Scripts\activate.bat
python ..\step4c_snn_strong.py --n 600 --seeds 1 2 --settings B --out step4c_seeds12
