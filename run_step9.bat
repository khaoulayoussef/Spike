@echo off
rem SpikeCheck step 9: answers the strongest reviewer remarks.
rem Run from D:\spk\spikecheck\results with (spk) active:  ..\run_step9.bat   (about 1 hour; Ctrl+C is safe, every line saves its own files)
rem 1) how loose is our bound at the real size? (a few minutes)
python ..\tv_looseness.py --data unsw --level L1 --no-ttl
rem 2) an ordinary MLP that receives EXACTLY the same Bernoulli noise as the SNN (floors 0.3, 0.4 and 0.5), 3 seeds
python ..\step8a_rigor.py --model mlpb --data unsw --level L1 --no-ttl --seed 0 --gammas 0.3 0.4 0.5 --slopes 25
python ..\step8a_rigor.py --model mlpb --data unsw --level L1 --no-ttl --seed 1 --gammas 0.3 0.4 0.5 --slopes 25
python ..\step8a_rigor.py --model mlpb --data unsw --level L1 --no-ttl --seed 2 --gammas 0.3 0.4 0.5 --slopes 25
python ..\summarize_step8.py
