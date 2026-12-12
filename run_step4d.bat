@echo off
cd /d D:\spk\spikecheck\results
call D:\spk\Scripts\activate.bat
python ..\step4d_gradient_free.py --n 600 --seeds 0 1 2 --settings B
