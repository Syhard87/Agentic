## Pipeline `20261215T084027Z` — **deploye**

Déclencheur : GitHub Actions (push, 3e6c949047dfa48d5fc37d0044c0558ed6b8a624) · durée : 7.4 s

Version : `v002` → `v003`

| # | Étape | Durée (s) | Statut |
|---|---|---|---|
| 1 | Détection / ingestion des nouvelles données | 0.0 | ok |
| 2 | Contrôles qualité (schéma, manquants, outliers) | 0.9 | ok |
| 3 | Prétraitement + (ré)entraînement | 6.3 | ok |
| 4 | Évaluation (vs baseline et modèle en production) | 0.1 | ok |
| 5 | Packaging du modèle (artefact versionné) | 0.1 | ok |
| 6 | Redéploiement (mise à jour du modèle servi) | 0.0 | ok |

Lot `v3_synthetique` : accepted — 3960 lignes valides, 40 en quarantaine. 

| Type | Modèle | RMSE € | MAE € | R² |
|---|---|---|---|---|
| Maison | baseline | 84,385 | 58,307 | 0.645 |
| Maison | champion | 76,542 | 51,591 | 0.708 |
| Maison | challenger | 74,848 | 50,767 | 0.721 |
| Appartement | baseline | 42,592 | 30,080 | 0.645 |
| Appartement | champion | 31,357 | 21,886 | 0.807 |
| Appartement | challenger | 31,471 | 21,835 | 0.806 |
