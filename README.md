# SpikeCheck

Do spiking intrusion detectors really resist attacks? Evidence at equal accuracy.
(Projet de master, ISSAT Kasserine. Working title.)

## Où on en est : checkpoint 1

| Étape | Ce qui est fait | Fichier |
|---|---|---|
| 0 | Télécharger les données NSL-KDD et vérifier leur empreinte | `download_data.py` |
| 1 | Poser des questions simples aux données (quelles colonnes sont des entiers, des fractions...) | `step1_data_checks.py` |
| 2 | Le garde `is_valid()` et le tailleur `project()` pour les enregistrements attaqués | `step2_project_is_valid.py` |
| 2b | Deux figures à partir des résultats | `make_charts.py` |

Pas encore fait : entraîner les modèles (SNN, MLP, UCS), les attaques, le tableau final.

## Tout lancer (Windows, invite de commande)

```
python -m pip install -r requirements.txt
run_all.bat
```

Résultats dans le dossier `results` : `step1_report.json`, `step2_report.json`,
`fig1_families.png`, `fig2_validity.png`.

Chiffres attendus : 125973 lignes d'entraînement, 22544 lignes de test ;
100 % des vraies lignes valides à L1, L2, L3 ; bruit aléatoire : 0 % valide avant
`project()`, 100 % après.

## Données

NSL-KDD n'est pas dans ce dépôt (dossier `data/` ignoré par git). `download_data.py`
le récupère depuis une copie publique GitHub et vérifie son empreinte SHA-256.
À vérifier : identité avec la copie officielle de l'université du Nouveau-Brunswick.

## Niveaux de contrainte

L0 libre ; L1 durée, octets, fragments, urgent (durée seulement plus longue) ;
L2 + comptages des 2 dernières secondes ; L3 + historique des 100 dernières
connexions. Jamais modifiés : protocole, service, flag, land, colonnes « dans la machine ».
La répartition exacte par niveau est un brouillon à vérifier.
