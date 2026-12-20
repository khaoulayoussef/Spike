@echo off
rem SNN CIC graines 1 et 2 (la graine 0 est deja faite). Depuis D:\spk\spikecheck\results :  ..\run_cic_snn_seeds.bat
set CIC=D:\spk\CIC-IDS-2017\MachineLearningCSV\MachineLearningCVE
for %%S in (1 2) do (
  echo === snn graine %%S ===
  python "%~dp0step10_fpr_category.py" --model snn --data cic --cic-dir "%CIC%" --seed %%S --gammas 0.4 --per-cat 100
)
echo TERMINE
