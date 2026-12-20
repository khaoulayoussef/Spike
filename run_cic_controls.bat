@echo off
rem SpikeCheck - controles MLP sur CIC-IDS2017 (3 graines x 2 modeles)
rem A lancer depuis D:\spk\spikecheck\results avec (spk) actif :  ..\run_cic_controls.bat
set CIC=D:\spk\CIC-IDS-2017\MachineLearningCSV\MachineLearningCVE
for %%S in (0 1 2) do (
  echo === mlpb graine %%S ===
  python "%~dp0step10_fpr_category.py" --model mlpb --data cic --cic-dir "%CIC%" --seed %%S --gammas 0.4 --per-cat 100
  echo === mlp gaussien graine %%S ===
  python "%~dp0step10_fpr_category.py" --model mlp --data cic --cic-dir "%CIC%" --seed %%S --sigmas 0.5 --per-cat 100
)
echo TERMINE
