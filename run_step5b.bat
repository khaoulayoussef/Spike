@echo off
REM Step 5b: UNSW-NB15, L1, no TTL, 10000 draws (tighter certificate) then T sweep 5 and 10.
REM Run from D:\spk\spikecheck\results with (spk) active.
python ..\step5a_unsw_spikecert.py --seed 0 --level L1 --gammas 0.0 0.4 --no-ttl --draws 10000 --no-rf
python ..\step5a_unsw_spikecert.py --seed 0 --level L1 --gammas 0.0 0.4 --no-ttl --T 10 --no-rf
python ..\step5a_unsw_spikecert.py --seed 0 --level L1 --gammas 0.0 0.4 --no-ttl --T 5 --no-rf
