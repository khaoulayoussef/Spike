@echo off
REM Marche depuis n'importe quel dossier (le script est cherche a cote de ce .bat). Resultats ecrits dans le dossier courant.
for %%S in (0 1 2) do (
  python "%~dp0step10_fpr_category.py" --model snn  --data unsw --level L1 --no-ttl --seed %%S --gammas 0.4 --per-cat 60
  python "%~dp0step10_fpr_category.py" --model mlpb --data unsw --level L1 --no-ttl --seed %%S --gammas 0.4 --per-cat 60
  python "%~dp0step10_fpr_category.py" --model mlp  --data unsw --level L1 --no-ttl --seed %%S --sigmas 0.5 --per-cat 60
)
