## Pipeline `20261215T133507Z` — **deploye**

Déclencheur : nouveau lot réel DVF 2026-S1 · durée : 4.4 s

Version : `v001` → `v002`

| # | Étape | Durée (s) | Statut |
|---|---|---|---|
| 1 | Détection / ingestion des nouvelles données | 0.0 | ok |
| 2 | Contrôles qualité (schéma, manquants, outliers) | 0.7 | ok |
| 3 | Prétraitement + (ré)entraînement | 3.4 | ok |
| 4 | Évaluation (vs baseline et modèle en production) | 0.2 | ok |
| 5 | Packaging du modèle (artefact versionné) | 0.1 | ok |
| 6 | Redéploiement (mise à jour du modèle servi) | 0.0 | ok |

Lot `v2_dvf_87_2026s1` : accepted — 2286 lignes valides, 0 en quarantaine. 

| Type | Modèle | RMSE € | MAE € | R² |
|---|---|---|---|---|
| Maison | baseline | 57,406 | 41,791 | 0.497 |
| Maison | champion | 50,872 | 37,790 | 0.605 |
| Maison | challenger | 51,439 | 38,105 | 0.596 |
| Appartement | baseline | 32,427 | 21,193 | 0.634 |
| Appartement | champion | 27,702 | 17,029 | 0.733 |
| Appartement | challenger | 27,435 | 16,861 | 0.738 |
