@echo off
rem SpikeCheck step 8b: give the SNN a fair chance (wider network, longer coding) and run NSL-KDD with the same protocol.
rem Run from D:\spk\spikecheck\results with (spk) active:  ..\run_step8b_equal_effort.bat   (LONG)
python ..\step8a_rigor.py --model snn --data unsw --level L1 --no-ttl --seed 0 --gammas 0.4 --hidden 256
python ..\step8a_rigor.py --model snn --data unsw --level L1 --no-ttl --seed 0 --gammas 0.4 --T 40
python ..\step8a_rigor.py --model snn --data nsl --level L1 --seed 0 --gammas 0.4
python ..\step8a_rigor.py --model snn --data nsl --level L1 --seed 1 --gammas 0.4
python ..\step8a_rigor.py --model snn --data nsl --level L1 --seed 2 --gammas 0.4
python ..\step8a_rigor.py --model mlp --data nsl --level L1 --seed 0 --sigmas 0.3 0.5
python ..\step8a_rigor.py --model mlp --data nsl --level L1 --seed 1 --sigmas 0.3 0.5
python ..\step8a_rigor.py --model mlp --data nsl --level L1 --seed 2 --sigmas 0.3 0.5
python ..\summarize_step8.py
