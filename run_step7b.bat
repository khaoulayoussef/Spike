@echo off
rem SpikeCheck step 7b: the SNN (gamma 0.4 only) on seeds 1 and 2, to pair with step 7a. LONG (several hours each).
rem Run from D:\spk\spikecheck\results with (spk) active:  ..\run_step7b.bat   (you can stop with Ctrl+C and resume line by line)
python ..\step5a_unsw_spikecert.py --seed 1 --level L1 --gammas 0.4 --no-ttl --no-rf
python ..\step5a_unsw_spikecert.py --seed 2 --level L1 --gammas 0.4 --no-ttl --no-rf
python ..\step5a_unsw_spikecert.py --seed 1 --level L2 --gammas 0.4 --no-ttl --no-rf
python ..\step5a_unsw_spikecert.py --seed 2 --level L2 --gammas 0.4 --no-ttl --no-rf
