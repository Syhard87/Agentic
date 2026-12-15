"""Prétraitement (étape 3) : règles d'outliers, actualisation des prix, features.

- `apply_rules`      : filtres manquants / zéros / outliers (règles de config.RULES)
- `PriceIndex`       : indice trimestriel par type de bien pour actualiser les
                       prix à la date du dernier trimestre observé. Utilise les
                       indices Notaires-INSEE si `data/external/insee_indices.csv`
                       est fourni, sinon un indice construit à partir de DVF
                       (médiane du prix/m² par trimestre, lissée sur 4 trimestres).
- `Preprocessor`     : prix/m² de référence par commune et code postal (encodage
                       cible lissé, calculé sur le TRAIN uniquement), centroïdes des
                       communes, construction de la matrice de features.
- `split_train_test` : split aléatoire déterministe (hash de id_mutation) : une
                       vente reste dans le même ensemble quand on ajoute des lots.
"""
from __future__ import annotations

import hashlib
import logging

import numpy as np
import pandas as pd

from . import config

log = logging.getLogger(__name__)

FEATURES = [
    "surface_reelle_bati", "nombre_pieces_principales", "surface_par_piece",
    "log_surface_terrain", "nb_dependances", "latitude", "longitude",
    "prix_m2_ref_commune", "prix_m2_ref_cp", "n_ventes_commune",
]


# --------------------------------------------------------------------------
# Règles de nettoyage
# --------------------------------------------------------------------------
def apply_rules(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    r = config.RULES
    counts = {"initial": len(df)}
    d = df.copy()

    def keep(mask, label):
        nonlocal d
        mask = mask.fillna(False)
        counts[label] = int((~mask).sum())
        d = d[mask]

    keep(d["type_local"].isin(config.TYPES_LOCAL), "type_non_logement")
    keep(d["valeur_fonciere"].between(r["prix_min"], r["prix_max"]), "prix_hors_bornes")
    smin = d["type_local"].map(r["surface_min"])
    smax = d["type_local"].map(r["surface_max"])
    keep((d["surface_reelle_bati"] >= smin) & (d["surface_reelle_bati"] <= smax), "surface_hors_bornes")
    keep(d["nombre_pieces_principales"].between(r["pieces_min"], r["pieces_max"]), "pieces_hors_bornes")
    d["surface_terrain"] = d["surface_terrain"].fillna(0)
    keep(d["surface_terrain"] <= r["terrain_max"], "terrain_hors_bornes")
    d["prix_m2"] = d["valeur_fonciere"] / d["surface_reelle_bati"]
    keep(d["prix_m2"].between(r["prix_m2_min"], r["prix_m2_max"]), "prix_m2_hors_bornes")
    lo, hi = r["prix_m2_quantiles"]
    q = d.groupby("type_local")["prix_m2"].quantile([lo, hi]).unstack()
    keep(d["prix_m2"].between(d["type_local"].map(q[lo]), d["type_local"].map(q[hi])),
         "prix_m2_quantiles_extremes")

    # Coordonnées manquantes -> centroïde de la commune
    cent = d.groupby("code_commune")[["latitude", "longitude"]].transform("median")
    d["latitude"] = d["latitude"].fillna(cent["latitude"])
    d["longitude"] = d["longitude"].fillna(cent["longitude"])
    keep(d["latitude"].notna(), "coordonnees_manquantes")
    counts["final"] = len(d)
    return d.reset_index(drop=True), counts


# --------------------------------------------------------------------------
# Split
# --------------------------------------------------------------------------
def is_test(ids: pd.Series, share: float = config.TEST_SHARE) -> pd.Series:
    def h(x):
        return int(hashlib.md5(str(x).encode()).hexdigest()[:8], 16) % 10_000 / 10_000
    return ids.map(h) < share


def split_train_test(df: pd.DataFrame):
    m = is_test(df["id_mutation"])
    return df[~m].reset_index(drop=True), df[m].reset_index(drop=True)


# --------------------------------------------------------------------------
# Indice de prix / actualisation
# --------------------------------------------------------------------------
def quarter(dates: pd.Series) -> pd.Series:
    return pd.to_datetime(dates).dt.to_period("Q").astype(str)


class PriceIndex:
    """Facteur d'actualisation par (type_local, trimestre) -> dernier trimestre."""

    def fit(self, df: pd.DataFrame):
        if config.INSEE_FILE.exists():
            ins = pd.read_csv(config.INSEE_FILE, dtype={"trimestre": str})
            self.source = "INSEE (Notaires-Insee)"
            idx = ins.pivot(index="trimestre", columns="type_local", values="indice")
        else:
            self.source = "DVF (médiane prix/m² trimestrielle lissée)"
            d = df.assign(q=quarter(df["date_mutation"]))
            med = d.groupby(["q", "type_local"])["prix_m2"].median().unstack()
            idx = med.sort_index().rolling(4, min_periods=1).mean()
        idx = idx.sort_index()
        self.index = idx
        self.last_quarter = idx.index[-1]
        self.factors = (idx.iloc[-1] / idx).to_dict()  # {type: {q: facteur}}
        return self

    def factor(self, types: pd.Series, dates: pd.Series) -> np.ndarray:
        # trimestre inconnu (postérieur au dernier connu) -> facteur 1 (prix courant)
        keys = pd.Series(list(zip(types, quarter(dates))), index=types.index)
        flat = {(t, q): f for t, d in self.factors.items() for q, f in d.items()}
        return keys.map(flat).fillna(1.0).to_numpy(dtype=float)


# --------------------------------------------------------------------------
# Préprocesseur (features géographiques)
# --------------------------------------------------------------------------
class Preprocessor:
    SMOOTHING = 20  # poids de la moyenne globale dans l'encodage cible

    def fit(self, train: pd.DataFrame):
        """`train` doit contenir prix_m2_actualise."""
        self.global_ref = train.groupby("type_local")["prix_m2_actualise"].median().to_dict()
        self.ref = {}
        for key in ["code_commune", "code_postal"]:
            g = train.groupby(["type_local", key])["prix_m2_actualise"].agg(["median", "size"])
            self.ref[key] = g
        com = train.groupby("code_commune").agg(
            nom_commune=("nom_commune", "first"), code_postal=("code_postal", "first"),
            latitude=("latitude", "median"), longitude=("longitude", "median"),
            n=("id_mutation", "size"))
        self.communes = com
        self.n_communes = com["n"].to_dict()
        return self

    def _ref(self, df: pd.DataFrame, key: str) -> np.ndarray:
        g = self.ref[key]
        k = self.SMOOTHING
        idx = pd.MultiIndex.from_arrays([df["type_local"].astype(str), df[key].astype(str)])
        g = g.set_axis(pd.MultiIndex.from_arrays(
            [g.index.get_level_values(0).astype(str), g.index.get_level_values(1).astype(str)]))
        m = g.reindex(idx)
        glob = df["type_local"].map(self.global_ref).to_numpy(dtype=float)
        med = m["median"].to_numpy(dtype=float)
        n = m["size"].fillna(0).to_numpy(dtype=float)
        return np.where(n > 0, (n * np.nan_to_num(med) + k * glob) / (n + k), glob)

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        d = df.copy()
        # coordonnées manquantes (ex. saisie dans l'app) -> centroïde commune
        cent = self.communes.reindex(d["code_commune"])
        d["latitude"] = d["latitude"].astype(float).fillna(pd.Series(cent["latitude"].values, index=d.index))
        d["longitude"] = d["longitude"].astype(float).fillna(pd.Series(cent["longitude"].values, index=d.index))
        d["surface_par_piece"] = d["surface_reelle_bati"] / d["nombre_pieces_principales"].clip(lower=1)
        d["log_surface_terrain"] = np.log1p(d["surface_terrain"].fillna(0))
        d["nb_dependances"] = d["nb_dependances"].fillna(0)
        d["prix_m2_ref_commune"] = self._ref(d, "code_commune")
        d["prix_m2_ref_cp"] = self._ref(d, "code_postal")
        d["n_ventes_commune"] = d["code_commune"].map(self.n_communes).fillna(0)
        return d[FEATURES].astype(float)
