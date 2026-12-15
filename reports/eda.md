# EDA — DVF Haute-Vienne (87), 07/2021 – 06/2026

## 1. Description

- Lots v1 + v2 (après agrégation des mutations) : **26 354 ventes** x 14 colonnes
- Période : 2021-07-01 → 2026-06-30
- Répartition : {'Maison': 18980, 'Appartement': 7374}
- Communes : 195

| Colonne | Type | Taux de manquants |
|---|---|---|
| id_mutation | string | 0.00% |
| date_mutation | datetime64[us] | 0.00% |
| type_local | string | 0.00% |
| valeur_fonciere | float64 | 0.00% |
| surface_reelle_bati | int64 | 0.00% |
| nombre_pieces_principales | int64 | 0.00% |
| surface_terrain | float64 | 0.00% |
| nb_dependances | float64 | 0.00% |
| code_postal | string | 0.00% |
| code_commune | string | 0.00% |
| nom_commune | string | 0.00% |
| longitude | float64 | 0.68% |
| latitude | float64 | 0.68% |

## 2. Nettoyage (règles de `src/config.py` → `RULES`)

| Règle | Lignes retirées |
|---|---|
| initial | 26 354 |
| type_non_logement | 0 |
| prix_hors_bornes | 539 |
| surface_hors_bornes | 49 |
| pieces_hors_bornes | 36 |
| terrain_hors_bornes | 790 |
| prix_m2_hors_bornes | 418 |
| prix_m2_quantiles_extremes | 493 |
| coordonnees_manquantes | 0 |
| final | 24 029 |

## 3. Maison vs Appartement (après nettoyage)

| type_local   |   ventes |   prix_median |   prix_m2_median |   surface_mediane |   pieces_mediane |   terrain_median |
|:-------------|---------:|--------------:|-----------------:|------------------:|-----------------:|-----------------:|
| Appartement  |     7166 |         80000 |             1575 |                56 |                3 |                0 |
| Maison       |    16863 |        135000 |             1493 |                90 |                4 |              970 |

## 4. Distributions

![prix m2](figures/distribution_prix_m2.png)

![prix surface](figures/distribution_prix_surface.png)

## 5. Évolution temporelle

- Ventes par trimestre : max 1 585 (2021-T3), min 883 (2024-T1).
- Maison : prix/m² médian 1 483 € (2021) → pic 1 623 € (2022) → 1 454 € (2026).
- Appartement : prix/m² médian 1 597 € (2021) → pic 1 708 € (2022) → 1 461 € (2026).

Les prix évoluent sur la période : un prix de début de période n'est pas comparable à un prix récent, d'où l'actualisation par un indice trimestriel avant l'entraînement.

![evolution](figures/evolution_trimestrielle.png)

## 6. Géographie

Le prix au m² médian varie de 808 € à 1 888 € d'une commune à l'autre (5e-95e centile, communes avec au moins 10 ventes). La localisation pèse donc fortement sur le prix, d'où la feature « prix au m² de référence par commune ».

![carte](figures/carte_prix_m2_communes.png)

Communes les plus chères (≥ 10 ventes) :

| Commune | Prix/m² médian | Ventes |
|---|---|---|
| Verneuil-sur-Vienne | 2 079 € | 185 |
| Couzeix | 2 046 € | 509 |
| Boisseuil | 2 034 € | 127 |
| Feytiat | 2 017 € | 287 |
| Chaptelat | 1 986 € | 78 |
| Isle | 1 940 € | 397 |
| Saint-Just-le-Martel | 1 907 € | 104 |
| Panazol | 1 900 € | 639 |
| Bosmie-l'Aiguille | 1 899 € | 144 |
| Le Vigen | 1 891 € | 102 |

Communes les moins chères :

| Commune | Prix/m² médian | Ventes |
|---|---|---|
| Saint-Sornin-Leulac | 806 € | 45 |
| Blond | 806 € | 46 |
| Lussac-les-Églises | 806 € | 61 |
| Les Cars | 801 € | 32 |
| Droux | 782 € | 46 |
| Saint-Léger-Magnazeix | 761 € | 35 |
| La Croix-sur-Gartempe | 750 € | 19 |
| Azat-le-Ris | 695 € | 19 |
| Blanzac | 687 € | 28 |
| Saint-Sornin-la-Marche | 662 € | 14 |
