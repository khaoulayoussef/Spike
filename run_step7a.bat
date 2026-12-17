@echo off
rem SpikeCheck step 7a: MLP + Gaussian noise control, 3 seeds, UNSW-NB15 (no TTL) levels L1 and L2, then NSL-KDD L1.
rem Run from D:\spk\spikecheck\results with (spk) active:  ..\run_step7a.bat
python ..\step7a_mlp_gaussian.py --data unsw --level L1 --no-ttl --seed 0 --target-acc 0.805
python ..\step7a_mlp_gaussian.py --data unsw --level L1 --no-ttl --seed 1 --target-acc 0.805
python ..\step7a_mlp_gaussian.py --data unsw --level L1 --no-ttl --seed 2 --target-acc 0.805
python ..\step7a_mlp_gaussian.py --data unsw --level L2 --no-ttl --seed 0 --target-acc 0.809
python ..\step7a_mlp_gaussian.py --data unsw --level L2 --no-ttl --seed 1 --target-acc 0.809
python ..\step7a_mlp_gaussian.py --data unsw --level L2 --no-ttl --seed 2 --target-acc 0.809
python ..\step7a_mlp_gaussian.py --data nsl --level L1 --seed 0
python ..\step7a_mlp_gaussian.py --data nsl --level L1 --seed 1
python ..\step7a_mlp_gaussian.py --data nsl --level L1 --seed 2
