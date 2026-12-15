## Pipeline `20261215T085539Z` — **deploye**

Déclencheur : GitHub Actions (push, 3856fc7c6aa26fca24b2b606a16c62d56430d679) · durée : 4.8 s

Version : `v001` → `v002`

| # | Étape | Durée (s) | Statut |
|---|---|---|---|
| 1 | Détection / ingestion des nouvelles données | 0.0 | ok |
| 2 | Contrôles qualité (schéma, manquants, outliers) | 0.5 | ok |
| 3 | Prétraitement + (ré)entraînement | 3.8 | ok |
| 4 | Évaluation (vs baseline et modèle en production) | 0.1 | ok |
| 5 | Packaging du modèle (artefact versionné) | 0.3 | ok |
| 6 | Redéploiement (mise à jour du modèle servi) | 0.0 | ok |

Lot `v2_synthetique` : accepted — 1980 lignes valides, 20 en quarantaine. 

| Type | Modèle | RMSE € | MAE € | R² |
|---|---|---|---|---|
| Maison | baseline | 57,414 | 41,762 | 0.513 |
| Maison | champion | 50,591 | 37,715 | 0.622 |
| Maison | challenger | 49,871 | 37,004 | 0.632 |
| Appartement | baseline | 32,621 | 21,226 | 0.598 |
| Appartement | champion | 25,204 | 16,611 | 0.760 |
| Appartement | challenger | 25,200 | 16,604 | 0.760 |
