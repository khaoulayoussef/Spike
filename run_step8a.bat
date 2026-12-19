@echo off
rem SpikeCheck step 8a: clean protocol (separate draws, same classifier, confidence intervals).
rem Run from D:\spk\spikecheck\results with (spk) active:  ..\run_step8a.bat
rem You can stop with Ctrl+C; every line saves its own files. First lines = UNSW L1, SNN then MLP, 3 seeds.
python ..\test_cert_bound.py
python ..\step8a_rigor.py --model snn --data unsw --level L1 --no-ttl --seed 0 --gammas 0.4
python ..\step8a_rigor.py --model mlp --data unsw --level L1 --no-ttl --seed 0 --sigmas 0.3 0.5
python ..\step8a_rigor.py --model snn --data unsw --level L1 --no-ttl --seed 1 --gammas 0.4
python ..\step8a_rigor.py --model mlp --data unsw --level L1 --no-ttl --seed 1 --sigmas 0.3 0.5
python ..\step8a_rigor.py --model snn --data unsw --level L1 --no-ttl --seed 2 --gammas 0.4
python ..\step8a_rigor.py --model mlp --data unsw --level L1 --no-ttl --seed 2 --sigmas 0.3 0.5
python ..\summarize_step8.py
