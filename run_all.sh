#!/bin/sh
# SpikeCheck - runs every step done so far (checkpoint 1), Linux/Mac version.
set -e
mkdir -p results
python3 download_data.py
cd results
python3 ../step1_data_checks.py
python3 ../step2_project_is_valid.py
python3 ../make_charts.py
echo "ALL DONE. See the folder results."
