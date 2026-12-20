@echo off
rem SpikeCheck step 8d: closes the open points of the article (clean protocol everywhere).
rem Run from D:\spk\spikecheck\results with (spk) active:  ..\run_step8d.bat   (VERY LONG, about 8 to 10 hours; Ctrl+C is safe, every line saves its own files)
rem 1) SNN with no noise floor: seeds 1 and 2 (seed 0 already done)
python ..\step8a_rigor.py --model snn --data unsw --level L1 --no-ttl --seed 1 --gammas 0
python ..\step8a_rigor.py --model snn --data unsw --level L1 --no-ttl --seed 2 --gammas 0
rem 2) SNN with intermediate floors, 3 seeds (each line trains 3 networks)
python ..\step8a_rigor.py --model snn --data unsw --level L1 --no-ttl --seed 0 --gammas 0.1 0.2 0.3
python ..\step8a_rigor.py --model snn --data unsw --level L1 --no-ttl --seed 1 --gammas 0.1 0.2 0.3
python ..\step8a_rigor.py --model snn --data unsw --level L1 --no-ttl --seed 2 --gammas 0.1 0.2 0.3
rem 3) 10,000 draws, no floor and floor 0.4 (seed 0)
python ..\step8a_rigor.py --model snn --data unsw --level L1 --no-ttl --seed 0 --gammas 0 0.4 --draws 10000
rem 4) more tuning of the SNN (seed 0): floor 0.5, other learning rate, more epochs
python ..\step8a_rigor.py --model snn --data unsw --level L1 --no-ttl --seed 0 --gammas 0.5
python ..\step8a_rigor.py --model snn --data unsw --level L1 --no-ttl --seed 0 --gammas 0.4 --lr 0.001
python ..\step8a_rigor.py --model snn --data unsw --level L1 --no-ttl --seed 0 --gammas 0.4 --lr 0.005
python ..\step8a_rigor.py --model snn --data unsw --level L1 --no-ttl --seed 0 --gammas 0.4 --epochs 60
python ..\summarize_step8.py
