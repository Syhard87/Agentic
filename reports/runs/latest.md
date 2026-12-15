## Pipeline `20261215T085350Z` — **deploye**

Déclencheur : build v1 (87) · durée : 4.6 s

Version : `None` → `v001`

| # | Étape | Durée (s) | Statut |
|---|---|---|---|
| 1 | Détection / ingestion des nouvelles données | 0.0 | ok |
| 2 | Contrôles qualité (schéma, manquants, outliers) | 0.8 | ok |
| 3 | Prétraitement + (ré)entraînement | 3.8 | ok |
| 4 | Évaluation (vs baseline et modèle en production) | 0.0 | ok |
| 5 | Packaging du modèle (artefact versionné) | 0.1 | ok |
| 6 | Redéploiement (mise à jour du modèle servi) | 0.0 | ok |

Lot `v1_dvf_87_2021_2025` : accepted — 26969 lignes valides, 0 en quarantaine. 

| Type | Modèle | RMSE € | MAE € | R² |
|---|---|---|---|---|
| Maison | baseline | 57,021 | 41,363 | 0.512 |
| Maison | challenger | 50,447 | 37,541 | 0.618 |
| Appartement | baseline | 32,633 | 21,128 | 0.605 |
| Appartement | challenger | 25,310 | 16,571 | 0.763 |
