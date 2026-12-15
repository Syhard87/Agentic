# EDA — DVF Seine-et-Marne (77), 2021-2025

## 1. Description

- Lot v1 (après agrégation des mutations) : **84 685 ventes** x 14 colonnes
- Période : 2021-01-04 → 2025-12-31
- Répartition : {'Maison': 52078, 'Appartement': 32607}
- Communes : 507

| Colonne | Type | Taux de manquants |
|---|---|---|
| id_mutation | string | 0.00% |
| date_mutation | datetime64[us] | 0.00% |
| type_local | string | 0.00% |
| valeur_fonciere | float64 | 0.00% |
| surface_reelle_bati | float64 | 0.00% |
| nombre_pieces_principales | float64 | 0.00% |
| surface_terrain | float64 | 0.00% |
| nb_dependances | float64 | 0.00% |
| code_postal | string | 0.00% |
| code_commune | string | 0.00% |
| nom_commune | string | 0.00% |
| longitude | float64 | 1.00% |
| latitude | float64 | 1.00% |

## 2. Nettoyage (règles de `src/config.py` → `RULES`)

| Règle | Lignes retirées |
|---|---|
| initial | 84 685 |
| type_non_logement | 0 |
| prix_hors_bornes | 203 |
| surface_hors_bornes | 101 |
| pieces_hors_bornes | 52 |
| terrain_hors_bornes | 121 |
| prix_m2_hors_bornes | 116 |
| prix_m2_quantiles_extremes | 1 680 |
| coordonnees_manquantes | 0 |
| final | 82 412 |

## 3. Maison vs Appartement (après nettoyage)

| type_local   |   ventes |   prix_median |   prix_m2_median |   surface_mediane |   pieces_mediane |   terrain_median |
|:-------------|---------:|--------------:|-----------------:|------------------:|-----------------:|-----------------:|
| Appartement  |    31842 |        170000 |             3309 |                56 |                3 |                0 |
| Maison       |    50570 |        286810 |             2990 |                96 |                4 |              522 |

## 4. Distributions

![prix m2](figures/distribution_prix_m2.png)

![prix surface](figures/distribution_prix_surface.png)

## 5. Évolution temporelle

Le volume de ventes est divisé par ~2 entre mi-2021 et début 2024 (remontée des taux), puis repart légèrement. Le prix au m² médian culmine en 2022 puis recule jusqu'en 2024 (surtout les maisons) : un prix de 2022 n'est pas comparable à un prix de 2025, d'où l'actualisation par un indice trimestriel avant l'entraînement.

![evolution](figures/evolution_trimestrielle.png)

## 6. Géographie

Gradient ouest → est très marqué : les communes proches de Paris et de Marne-la-Vallée (ouest/nord-ouest) sont nettement plus chères que l'est rural. D'où la feature « prix au m² de référence par commune ».

![carte](figures/carte_prix_m2_communes.png)

Communes les plus chères (≥ 10 ventes) :

| Commune | Prix/m² médian | Ventes |
|---|---|---|
| Serris | 4 705 € | 548 |
| Magny-le-Hongre | 4 583 € | 548 |
| Chessy | 4 542 € | 509 |
| Montévrain | 4 522 € | 1125 |
| Fontainebleau | 4 513 € | 1150 |
| Ferrières-en-Brie | 4 467 € | 292 |
| Bussy-Saint-Georges | 4 359 € | 1790 |
| Barbizon | 4 323 € | 110 |
| Bailly-Romainvilliers | 4 247 € | 438 |
| Bois-le-Roi | 4 107 € | 350 |

Communes les moins chères :

| Commune | Prix/m² médian | Ventes |
|---|---|---|
| Verdelot | 1 552 € | 34 |
| Gironville | 1 551 € | 10 |
| Mondreville | 1 544 € | 14 |
| Bezalles | 1 541 € | 10 |
| Beauchery-Saint-Martin | 1 500 € | 19 |
| Villiers-sur-Seine | 1 488 € | 17 |
| Noyen-sur-Seine | 1 460 € | 28 |
| Vaux-sur-Lunain | 1 438 € | 14 |
| Montceaux-lès-Provins | 1 389 € | 19 |
| Beaumont-du-Gâtinais | 1 360 € | 79 |
