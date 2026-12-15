# EDA — DVF Haute-Vienne (87), 2021-2025

## 1. Description

- Lot v1 (après agrégation des mutations) : **26 969 ventes** x 14 colonnes
- Période : 2021-01-04 → 2025-12-31
- Répartition : {'Maison': 19450, 'Appartement': 7519}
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
| longitude | float64 | 0.72% |
| latitude | float64 | 0.72% |

## 2. Nettoyage (règles de `src/config.py` → `RULES`)

| Règle | Lignes retirées |
|---|---|
| initial | 26 969 |
| type_non_logement | 0 |
| prix_hors_bornes | 570 |
| surface_hors_bornes | 50 |
| pieces_hors_bornes | 36 |
| terrain_hors_bornes | 805 |
| prix_m2_hors_bornes | 441 |
| prix_m2_quantiles_extremes | 502 |
| coordonnees_manquantes | 0 |
| final | 24 565 |

## 3. Maison vs Appartement (après nettoyage)

| type_local   |   ventes |   prix_median |   prix_m2_median |   surface_mediane |   pieces_mediane |   terrain_median |
|:-------------|---------:|--------------:|-----------------:|------------------:|-----------------:|-----------------:|
| Appartement  |     7308 |         80000 |             1572 |                56 |                3 |                0 |
| Maison       |    17257 |        135000 |             1485 |                90 |                4 |              974 |

## 4. Distributions

![prix m2](figures/distribution_prix_m2.png)

![prix surface](figures/distribution_prix_surface.png)

## 5. Évolution temporelle

- Ventes par trimestre : max 1 585 (2021-T3), min 883 (2024-T1).
- Maison : prix/m² médian 1 407 € (2021) → pic 1 624 € (2022) → 1 489 € (2025).
- Appartement : prix/m² médian 1 421 € (2021) → pic 1 708 € (2022) → 1 505 € (2025).

Les prix évoluent sur la période : un prix de début de période n'est pas comparable à un prix récent, d'où l'actualisation par un indice trimestriel avant l'entraînement.

![evolution](figures/evolution_trimestrielle.png)

## 6. Géographie

Le prix au m² médian varie de 786 € à 1 875 € d'une commune à l'autre (5e-95e centile, communes avec au moins 10 ventes). La localisation pèse donc fortement sur le prix, d'où la feature « prix au m² de référence par commune ».

![carte](figures/carte_prix_m2_communes.png)

Communes les plus chères (≥ 10 ventes) :

| Commune | Prix/m² médian | Ventes |
|---|---|---|
| Verneuil-sur-Vienne | 2 079 € | 187 |
| Boisseuil | 2 051 € | 132 |
| Couzeix | 2 030 € | 538 |
| Feytiat | 1 975 € | 291 |
| Chaptelat | 1 955 € | 77 |
| Isle | 1 936 € | 404 |
| Bosmie-l'Aiguille | 1 924 € | 145 |
| Saint-Just-le-Martel | 1 902 € | 108 |
| Panazol | 1 897 € | 663 |
| Rilhac-Rancon | 1 880 € | 227 |

Communes les moins chères :

| Commune | Prix/m² médian | Ventes |
|---|---|---|
| Droux | 782 € | 46 |
| Mortemart | 781 € | 13 |
| Breuilaufa | 772 € | 10 |
| Les Billanges | 763 € | 27 |
| Blond | 762 € | 47 |
| Saint-Léger-Magnazeix | 761 € | 31 |
| La Croix-sur-Gartempe | 750 € | 19 |
| Blanzac | 687 € | 28 |
| Azat-le-Ris | 678 € | 16 |
| Saint-Sornin-la-Marche | 658 € | 13 |
