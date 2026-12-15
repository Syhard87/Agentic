"""Téléchargement et mise en forme du jeu DVF (géolocalisé) pour la zone choisie.

Sortie : un lot au schéma `config.BATCH_SCHEMA` (une ligne = une vente d'un logement).

Règles d'agrégation des mutations (cf. notice DVF) :
- une mutation peut contenir plusieurs lignes (plusieurs parcelles, natures de
  culture, lots, dépendances) mais `valeur_fonciere` est le prix TOTAL ;
- on ne garde que les mutations "Vente" contenant exactement UN logement
  (Maison ou Appartement), pour pouvoir lui attribuer le prix ;
- les dépendances (caves, garages, parkings) sont comptées (`nb_dependances`) ;
- la surface de terrain est la somme des parcelles distinctes de la mutation ;
- les mutations contenant aussi un local commercial/industriel sont exclues.
"""
from __future__ import annotations

import logging
import urllib.request

import pandas as pd

from . import config

log = logging.getLogger(__name__)


def download(years=None, dep: str = config.DEPARTEMENT, force: bool = False) -> list:
    years = years or config.DVF_YEARS
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    paths = []
    for year in years:
        dest = config.RAW_DIR / f"dvf_{dep}_{year}.csv.gz"
        if force or not dest.exists():
            url = config.DVF_URL.format(year=year, dep=dep)
            log.info("Téléchargement %s", url)
            urllib.request.urlretrieve(url, dest)
        paths.append(dest)
    return paths


def load_raw(paths) -> pd.DataFrame:
    frames = [pd.read_csv(p, dtype=str, low_memory=False) for p in paths]
    return pd.concat(frames, ignore_index=True)


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def clean_raw(raw: pd.DataFrame) -> pd.DataFrame:
    """Transforme les lignes DVF brutes en une ligne par vente de logement."""
    df = raw[raw["nature_mutation"] == "Vente"].copy()
    log.info("Lignes 'Vente' : %d", len(df))

    # Mutations contenant un local commercial/industriel -> prix non attribuable
    has_other = df.groupby("id_mutation")["type_local"].apply(
        lambda s: s.str.startswith("Local").any()
    )
    df = df[~df["id_mutation"].isin(has_other[has_other].index)]

    # Logements distincts par mutation (une même maison peut apparaître sur
    # plusieurs lignes, une par nature de culture de la parcelle)
    logements = df[df["type_local"].isin(config.TYPES_LOCAL)].drop_duplicates(
        ["id_mutation", "id_parcelle", "type_local", "surface_reelle_bati",
         "nombre_pieces_principales", "lot1_numero"]
    )
    n_log = logements.groupby("id_mutation").size()
    single = n_log[n_log == 1].index
    log.info("Mutations avec 1 seul logement : %d (écartées : %d)",
             len(single), int((n_log > 1).sum()))
    logements = logements[logements["id_mutation"].isin(single)].set_index("id_mutation")

    sub = df[df["id_mutation"].isin(single)]
    # Terrain : somme sur parcelles/cultures distinctes
    terr = (sub.drop_duplicates(["id_mutation", "id_parcelle", "code_nature_culture",
                                 "surface_terrain"])
               .assign(st=lambda d: _num(d["surface_terrain"]))
               .groupby("id_mutation")["st"].sum(min_count=1))
    dep = (sub[sub["type_local"] == "Dépendance"]
           .drop_duplicates(["id_mutation", "id_parcelle", "lot1_numero"])
           .groupby("id_mutation").size())

    out = pd.DataFrame({
        "id_mutation": logements.index,
        "date_mutation": logements["date_mutation"].values,
        "type_local": logements["type_local"].values,
        "valeur_fonciere": _num(logements["valeur_fonciere"]).values,
        "surface_reelle_bati": _num(logements["surface_reelle_bati"]).values,
        "nombre_pieces_principales": _num(logements["nombre_pieces_principales"]).values,
        "surface_terrain": terr.reindex(logements.index).values,
        "nb_dependances": dep.reindex(logements.index).fillna(0).values,
        "code_postal": logements["code_postal"].values,
        "code_commune": logements["code_commune"].values,
        "nom_commune": logements["nom_commune"].values,
        "longitude": _num(logements["longitude"]).values,
        "latitude": _num(logements["latitude"]).values,
    })
    # Le terrain d'un appartement (parcelle de la copropriété) n'est pas privatif
    out.loc[out["type_local"] == "Appartement", "surface_terrain"] = 0.0
    out["surface_terrain"] = out["surface_terrain"].fillna(0.0)
    out = out.dropna(subset=["valeur_fonciere"])
    return out[config.BATCH_COLUMNS].sort_values("date_mutation").reset_index(drop=True)
