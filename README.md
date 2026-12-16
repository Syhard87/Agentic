# Estimation immobilière — Haute-Vienne (87)

Moteur d'estimation du prix de vente d'une maison ou d'un appartement, entraîné sur
les **Demandes de Valeurs Foncières (DVF)** de juillet 2021 à juin 2026 (les cinq
ans publiés par la DGFiP). Le pipeline est **automatisé** :
déposer un nouveau lot de données suffit à relancer qualité → réentraînement →
évaluation → artefact versionné → redéploiement.

## Zone choisie : Haute-Vienne (87)

> Branche `dept-87`. La branche `main` contient la même chaîne appliquée à la
> Seine-et-Marne (77), l'une des zones proposées par le sujet.

- Le marché est majoritairement composé de maisons : **18 980 maisons** pour
  **7 374 appartements** vendus. Il y a assez de ventes de chaque type pour
  entraîner deux modèles séparés.
- Le marché est très contrasté : l'agglomération de Limoges (Couzeix, Panazol,
  Feytiat…) dépasse 1 900 €/m², alors que les communes rurales du nord du
  département descendent sous 800 €/m². La géographie est donc un vrai enjeu de
  modélisation.
- Le volume est plus petit (~26 000 ventes) et un entraînement complet prend
  ~5 s.

### Changer de département

La zone se règle dans `src/config.py` (dictionnaire `ZONES`) ou avec la variable
d'environnement `DEPARTEMENT` ; sur cette branche, la valeur par défaut est `87`.

- `main` : Seine-et-Marne (77), conforme au sujet.
- branche [`dept-87`](https://github.com/Syhard87/Agentic/tree/dept-87) :
  Haute-Vienne (87), avec ses propres données, modèles et runs CI.

Pour ajouter un autre département, ajoute une entrée dans `ZONES` (nom, emprise
lat/lon), puis repars de données vides et lance `make data && make pipeline`.

## Démarrage rapide

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
make data       # télécharge DVF 87 (07/2021-12/2025) -> lot v1 dans data/incoming/
make pipeline   # qualité -> entraînement -> évaluation -> artefact -> mise en prod
# 1er semestre 2026 : fichier national seulement (voir « Données »)
python scripts/extract_dvf_national.py   # -> data/raw/dvf_87_2026s1.csv.gz
make data-2026  # lot v2 dans data/incoming/
make pipeline   # réentraînement, duel v001 / v002
make app        # http://localhost:5000
```

> Le dépôt contient déjà les lots v1 et v2 ingérés et le modèle `v002` en production :
> `make app` fonctionne directement après `pip install`.

## Structure

```
src/
  config.py      zone, chemins, schéma d'un lot, règles d'outliers, seuils
  dvf.py         téléchargement DVF + agrégation des mutations (1 ligne = 1 vente)
  ingest.py      ÉTAPE 1 : détection des lots dans data/incoming/, manifeste
  quality.py     ÉTAPE 2 : schéma, manquants, valeurs invalides, doublons, dérive
  features.py    ÉTAPE 3 : outliers, indice de prix, prix/m² de référence, split
  train.py       ÉTAPES 3-4 : baseline / Random Forest / Gradient Boosting, métriques
  registry.py    ÉTAPES 5-6 : artefact versionné, promotion, historique
  pipeline.py    orchestrateur (CLI)
app/             Flask : formulaire, API JSON, bouton « Relancer le pipeline »
scripts/
  build_base.py      construit un lot DVF réel : v1 (07/2021-12/2025) ou v2 (--periode 2026s1)
  extract_dvf_national.py  extrait le département du fichier DVF national (1er semestre 2026)
  build_streets.py   référentiel des rues (code postal + position) pour l'app
  generate_batch.py  lot synthétique pour tester les garde-fous
  eda.py             analyse exploratoire -> reports/eda.md + figures
data/
  incoming/   zone de dépôt surveillée (déclencheur)
  batches/    lots acceptés = données d'entraînement
  quarantine/ lignes rejetées par les contrôles qualité
  manifest.json  traçabilité des lots (hash, rapport qualité)
models/
  registry/vNNN/  bundle.joblib + metrics.json
  current.json    version servie   ·   history.json  historique des runs
reports/
  eda.md, figures/   EDA
  runs/              logs + résumé JSON/Markdown de chaque exécution du pipeline
.github/workflows/pipeline.yml   CI : déclenchement automatique
```

## Données et prétraitement

**Source :** [DVF géolocalisées](https://files.data.gouv.fr/geo-dvf/latest/csv/)
(data.gouv.fr), département 87, du 1er juillet 2021 au 30 juin 2026 (`config.DVF_PERIOD`).

- Lot **v1** : fichiers départementaux 2021 à 2025, filtrés à partir du 1er juillet
  2021 (24 068 ventes, `scripts/build_base.py`).
- Lot **v2** : 1er semestre 2026 (2 286 ventes). Les fichiers par département de
  files.data.gouv.fr s'arrêtent à 2025 : ce semestre n'existe qu'en fichier
  national (`full-2026-s1.csv.gz`). `scripts/extract_dvf_national.py` en extrait le
  département ; l'option `--fichier` accepte un fichier déjà téléchargé avec le
  navigateur. Puis `python scripts/build_base.py --periode 2026s1`.

**Agrégation des mutations** (`src/dvf.py`) : dans DVF, une vente peut s'étaler sur
plusieurs lignes (parcelles, lots, dépendances), alors que `valeur_fonciere` est le
prix **total** de la vente. Les règles appliquées :

- on garde `nature_mutation == "Vente"` ;
- on ne garde que les mutations contenant **exactement un** logement (Maison ou
  Appartement). Ce critère écarte ~1 800 ventes multi-logements, dont le prix ne
  peut pas être attribué à un seul bien ;
- on exclut les mutations qui contiennent aussi un local commercial ou industriel ;
- les dépendances (cave, garage) sont comptées. Le terrain est la somme des
  parcelles distinctes, et il est mis à 0 pour un appartement, car la parcelle de
  la copropriété n'est pas privative.

**Règles d'outliers** (`config.RULES`, appliquées à chaque entraînement) :

| Règle | Seuil |
|---|---|
| Prix | 15 k€ – 3 M€ |
| Surface | Appartement 10–250 m², Maison 20–400 m² |
| Pièces | 1 – 12 |
| Terrain | ≤ 20 000 m² |
| Prix au m² | 300 – 12 000 €/m², puis rognage des 1 % extrêmes par type |
| Coordonnées manquantes (1 %) | remplacées par le centroïde de la commune |

**Actualisation des prix :** les prix de 2021 et de 2026 ne sont pas comparables
(pic en 2022, puis baisse). Chaque prix est donc ramené au dernier trimestre
connu, à l'aide d'un indice trimestriel par type de bien :
- les **indices Notaires-INSEE**, si le fichier `data/external/insee_indices.csv`
  est fourni (colonnes `trimestre` au format `2024Q3`, `type_local`, `indice`) ;
- sinon, un indice calculé à partir de DVF : médiane trimestrielle du prix au m²,
  lissée sur 4 trimestres.

**Features :** surface, nombre de pièces, surface par pièce, log(terrain),
dépendances, latitude/longitude, **prix au m² de référence de la commune et du
code postal** (encodage cible lissé, calculé sur le train uniquement) et nombre de
ventes dans la commune.

**Split :** aléatoire, 80/20, déterministe par hash de `id_mutation`. Une vente reste
toujours dans le même ensemble quand on ajoute des lots, ce qui permet de comparer
honnêtement l'ancien et le nouveau modèle sur les mêmes ventes de test.

## Modélisation et métriques (v002, jeu de test)

Il y a un modèle par type de bien. La cible est log(prix actualisé). Le meilleur
candidat est choisi sur un jeu de validation interne au train ; à 1 % de RMSE près,
le Gradient Boosting est préféré au Random Forest, car son artefact est environ
30 fois plus léger. Les métriques ci-dessous sont en € au prix de la date de vente.

| Type | Modèle | RMSE | MAE | R² |
|---|---|---|---|---|
| Maison | baseline linéaire | 57 406 € | 41 791 € | 0,497 |
| Maison | Gradient Boosting | 51 439 € | 38 105 € | **0,596** |
| Appartement | baseline linéaire | 32 427 € | 21 193 € | 0,634 |
| Appartement | Gradient Boosting | 27 435 € | 16 861 € | **0,738** |

Les scores sont plus bas que dans le 77 (R² 0,70 et 0,81), pour deux raisons :
il y a 3 fois moins de ventes, et le marché rural est très hétérogène (état des
biens, maisons à rénover). DVF ne contient aucune variable sur l'état du bien.

Le détail complet se trouve dans `models/registry/v002/metrics.json`, et l'EDA dans
[`reports/eda.md`](reports/eda.md).

## Pipeline automatisé (phase B)

```mermaid
flowchart LR
    A[Nouveau lot<br>data/incoming/*.csv] -->|git push| B[GitHub Actions]
    B --> C[1. Détection]
    C --> D[2. Contrôles qualité<br>schéma · manquants · outliers]
    D -->|lignes invalides| Q[(quarantine/)]
    D --> E[3. Prétraitement +<br>réentraînement]
    E --> F[4. Évaluation<br>vs baseline et vs modèle en prod]
    F --> G[5. Artefact versionné<br>models/registry/vNNN]
    G -->|RMSE ≤ champion +5 %| H[6. Promotion<br>models/current.json]
    H -->|commit du bot| I[App redéployée<br>rechargement à chaud / Render]
```

**Déclencheurs :**
1. **GitHub Actions** (principal) : tout push qui modifie `data/incoming/**` sur `main` ou `dept-87`.
   Le workflow peut aussi être lancé à la main depuis l'onglet *Actions*.
2. **Bouton « Relancer le pipeline »** dans l'app, qui enchaîne les mêmes étapes en
   tâche de fond.
3. **CLI** : `make pipeline` (ou `make force` pour réentraîner sans nouveau lot).

**Garde-fous :**
- un lot dont le schéma est invalide, ou qui contient plus de 10 % de lignes
  invalides, est rejeté ;
- un nouveau modèle n'est promu que si sa RMSE ne dépasse pas celle du modèle en
  production de plus de 5 %, mesurée sur le même jeu de test ;
- l'app recharge `models/current.json` à chaque requête : elle n'a pas besoin de
  redémarrer.

### Démontrer la phase B

Sur cette branche, la phase B tourne sur de **vraies** nouvelles données : le lot v1
(07/2021 → 12/2025) a produit `v001`, puis le lot v2 (DVF du 1er semestre 2026) a
déclenché le réentraînement.

```bash
python scripts/extract_dvf_national.py --fichier full-2026-s1.csv.gz
python scripts/build_base.py --periode 2026s1    # -> data/incoming/v2_dvf_87_2026s1.csv.gz
git add data/incoming/v2_dvf_87_2026s1.csv.gz
git commit -m "data: lot v2 (DVF 2026-S1)"
git push
```

Ensuite, dans l'onglet **Actions** du dépôt :
1. le run démarre tout seul ;
2. son résumé affiche les étapes, leurs durées et le tableau baseline / champion /
   challenger ;
3. les logs sont téléchargeables en artefact CI ;
4. le bot commite le nouveau modèle et le passe en production.

Résultat (run `20261215T133507Z`, `reports/runs/`) : le lot v2 est accepté (2 286
ventes valides, aucune en quarantaine) et la v002 est promue.

| | v001 | v002 |
|---|---|---|
| Données | 07/2021 → 12/2025 | 07/2021 → 06/2026 |
| RMSE Maison (même test) | 50 872 € | 51 439 € (+1,1 %, dans la tolérance de 5 %) |
| RMSE Appartement (même test) | 27 702 € | 27 435 € |
| Modèle retenu Maison / Appartement | GB / GB | GB / GB |
| Indice Maison (prix/m² lissé, dernier trimestre) | 1 509 € (2025T4) | 1 503 € (2026T2) |
| Indice Appartement | 1 498 € (2025T4) | 1 481 € (2026T2) |
| Estimation moyenne, ~4 900 biens du test : Maison | — | **−0,9 %** (10e-90e centile : −7 % / +7 %) |
| Estimation moyenne, ~4 900 biens du test : Appartement | — | **−1,6 %** (−7 % / +5 %) |
| Maison 100 m², 5 p., 500 m² terrain, Limoges | 212 400 € | 211 100 € |
| Appartement 60 m², 3 p., Limoges | 88 700 € | 85 900 € |

La v002 suit le léger recul des prix du 1er semestre 2026. Pour les maisons, sa
RMSE est un peu moins bonne que celle de la v001, mais reste dans la tolérance :
le garde-fou des 5 % évite de bloquer un modèle à jour pour un écart de cet ordre.
Un bien isolé peut varier de plusieurs pour cent d'une version à l'autre : pour
comparer deux versions, il faut regarder l'écart moyen sur un jeu de biens.

Le script `scripts/generate_batch.py` génère toujours un lot synthétique pour
tester les garde-fous (lignes invalides, dérive de prix), mais il n'est plus
utilisé pour les modèles servis.

## Déploiement cloud (optionnel)

[Render](https://render.com) : *New → Blueprint →* ce dépôt (le fichier `render.yaml`
est fourni). Avec `autoDeploy`, chaque commit de modèle publié par le pipeline
redéploie l'app. Le bouton pipeline est alors protégé par la variable
`ADMIN_TOKEN`. Pour forcer un redéploiement depuis la CI, ajoute le secret GitHub
`RENDER_DEPLOY_HOOK`.

## Situer le bien : code postal et rue

Le modèle utilise la position du bien (latitude, longitude) et le prix de
référence du code postal. Sans précision, l'application place le bien au centre
de la commune, avec son code postal le plus fréquent. Le formulaire permet de
choisir **le code postal** (Limoges : 87000, 87100, 87280) et **la rue**, avec
une liste de suggestions.

Les rues viennent des ventes DVF elles-mêmes : `scripts/build_streets.py` construit
`data/external/rues_87.csv.gz` (20 269 rues, dont 1 467 à Limoges), avec pour
chaque rue son code postal et la position médiane des ventes. Ce fichier ne
contient ni prix ni personne.

Gain mesuré sur les ventes de Limoges du jeu de test (modèle v002) :

| Position donnée au modèle | Appartements : R² | Erreur médiane | Maisons : R² | Erreur médiane |
|---|---|---|---|---|
| Centre de la commune, code postal 87100 (avant) | 0,666 | 18,1 % | 0,485 | 17,7 % |
| Centre de la commune, bon code postal | 0,676 | 18,6 % | 0,533 | 17,6 % |
| **Centre de la rue, bon code postal** | **0,734** | **14,2 %** | **0,539** | **17,5 %** |
| Coordonnées exactes de la vente | 0,743 | 14,0 % | 0,539 | 17,6 % |

Exemple, appartement de 65 m², 3 pièces : 51 500 € rue Marcel Madoumier (87100),
104 800 € rue Montmailler (87000). Les ventes réelles de ces deux rues sont à
793 et 1 668 €/m² (médianes actualisées).

## API

```bash
curl -X POST localhost:5000/api/predict -H 'Content-Type: application/json' \
  -d '{"type_local":"Maison","code_commune":"87085","surface_reelle_bati":100,
       "nombre_pieces_principales":5,"surface_terrain":500,"nb_dependances":1,
       "code_postal":"87000","rue":"Rue Montmailler"}'   # code_postal et rue facultatifs
curl localhost:5000/api/communes/87085    # codes postaux et rues de Limoges
curl localhost:5000/api/model             # version + métriques
curl -X POST localhost:5000/api/pipeline/run   # relance le pipeline
curl localhost:5000/api/pipeline/status        # état + logs du dernier run
```

## CRISP-DM — itération 2 (appartements)

- `notebooks/crisp_dm_iteration2_appartements.ipynb` : retrait des prix de référence, ajout de la
  date de vente, comparaison de la famille des arbres de décision (arbre, Random Forest,
  Gradient Boosting, XGBoost, LightGBM), découpage train / validation / test dans le temps
  (test : 1er semestre 2026).
- `notebooks/crisp_dm_iteration2_ameliorations.ipynb` : audit qualité, biais, puis les propositions
  une à une (périmètre Limoges + couronne, DPE, valeurs aberrantes, distance au centre, données
  synthétiques), fourchette de prix et interprétation. Résultats dans `reports/crisp_dm_it2/`.
- DPE : `make dpe` télécharge les DPE de l'ADEME (data.ademe.fr) et les relie aux ventes par
  l'adresse ; le résultat, sans adresse, est dans `data/external/dpe_appartements_ventes.csv`.

| Étape (test 1er semestre 2026, Limoges + couronne) | R² | Erreur médiane |
|---|---|---|
| Itération 1 : Lasso | 0,50 | 20,9 % |
| LightGBM, sans prix de référence, avec la date | 0,69 | 16,7 % |
| + périmètre Limoges et couronne | 0,70 | 16,3 % |
| + DPE | 0,72 | 15,1 % |
| + règles métier seules pour les valeurs aberrantes | 0,73 | 15,3 % |

Dans l'application : pour un appartement de Limoges ou de sa couronne (11 communes à moins de
15 km), le prix de l'itération 2 est affiché, avec l'étiquette DPE et l'année de construction
(facultatives) et une fourchette à 8 chances sur 10 ; le prix du modèle v002 reste affiché pour
comparer. Le modèle (`models/iteration2/`) se réentraîne avec `make iteration2`.
