#!/bin/sh
set -e
mkdir -p results
python3 check_gpu.py
cd results
python3 ../step3_train_models.py "$@"
python3 ../make_charts.py
