## Pipeline `20261215T082459Z` — **deploye**

Déclencheur : build v1 · durée : 11.3 s

Version : `None` → `v001`

| # | Étape | Durée (s) | Statut |
|---|---|---|---|
| 1 | Détection / ingestion des nouvelles données | 0.0 | ok |
| 2 | Contrôles qualité (schéma, manquants, outliers) | 2.7 | ok |
| 3 | Prétraitement + (ré)entraînement | 8.4 | ok |
| 4 | Évaluation (vs baseline et modèle en production) | 0.0 | ok |
| 5 | Packaging du modèle (artefact versionné) | 0.1 | ok |
| 6 | Redéploiement (mise à jour du modèle servi) | 0.0 | ok |

Lot `v1_dvf_77_2021_2025` : accepted — 84685 lignes valides, 1 en quarantaine. 

| Type | Modèle | RMSE € | MAE € | R² |
|---|---|---|---|---|
| Maison | baseline | 83,656 | 57,963 | 0.637 |
| Maison | challenger | 75,841 | 51,391 | 0.701 |
| Appartement | baseline | 41,903 | 29,712 | 0.654 |
| Appartement | challenger | 31,287 | 21,574 | 0.807 |
