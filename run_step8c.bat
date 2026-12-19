@echo off
rem SpikeCheck step 8c: re-run the remaining controls and level L2 with the clean protocol (step 8a).
rem Run from D:\spk\spikecheck\results with (spk) active:  ..\run_step8c.bat   (LONG; Ctrl+C is safe, every line saves its own files)
rem 1) the no-noise controls (the certificate should collapse)
python ..\step8a_rigor.py --model snn --data unsw --level L1 --no-ttl --seed 0 --gammas 0
python ..\step8a_rigor.py --model mlp --data unsw --level L1 --no-ttl --seed 0 --sigmas 0.05
python ..\step8a_rigor.py --model mlp --data unsw --level L1 --no-ttl --seed 1 --sigmas 0.05
python ..\step8a_rigor.py --model mlp --data unsw --level L1 --no-ttl --seed 2 --sigmas 0.05
rem 2) level L2 (18 movable columns), 3 seeds
python ..\step8a_rigor.py --model mlp --data unsw --level L2 --no-ttl --seed 0 --sigmas 0.3 0.5
python ..\step8a_rigor.py --model mlp --data unsw --level L2 --no-ttl --seed 1 --sigmas 0.3 0.5
python ..\step8a_rigor.py --model mlp --data unsw --level L2 --no-ttl --seed 2 --sigmas 0.3 0.5
python ..\step8a_rigor.py --model snn --data unsw --level L2 --no-ttl --seed 0 --gammas 0.4
python ..\step8a_rigor.py --model snn --data unsw --level L2 --no-ttl --seed 1 --gammas 0.4
python ..\step8a_rigor.py --model snn --data unsw --level L2 --no-ttl --seed 2 --gammas 0.4
python ..\summarize_step8.py
