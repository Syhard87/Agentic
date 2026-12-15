## Pipeline `20261215T083747Z` — **deploye**

Déclencheur : GitHub Actions (push, c0b404c7e23e154996c95de005f0b848377aa477) · durée : 9.0 s

Version : `v001` → `v002`

| # | Étape | Durée (s) | Statut |
|---|---|---|---|
| 1 | Détection / ingestion des nouvelles données | 0.0 | ok |
| 2 | Contrôles qualité (schéma, manquants, outliers) | 1.2 | ok |
| 3 | Prétraitement + (ré)entraînement | 7.4 | ok |
| 4 | Évaluation (vs baseline et modèle en production) | 0.2 | ok |
| 5 | Packaging du modèle (artefact versionné) | 0.1 | ok |
| 6 | Redéploiement (mise à jour du modèle servi) | 0.1 | ok |

Lot `v2_synthetique` : accepted — 3959 lignes valides, 41 en quarantaine. 

| Type | Modèle | RMSE € | MAE € | R² |
|---|---|---|---|---|
| Maison | baseline | 83,441 | 57,815 | 0.639 |
| Maison | champion | 75,628 | 51,431 | 0.704 |
| Maison | challenger | 75,240 | 51,093 | 0.707 |
| Appartement | baseline | 42,293 | 29,863 | 0.647 |
| Appartement | champion | 31,396 | 21,734 | 0.805 |
| Appartement | challenger | 30,986 | 21,544 | 0.810 |
