"""Modèle de l'itération 2 CRISP-DM, servi par l'application (appartements, Limoges et sa couronne).

Reprend la configuration retenue dans notebooks/crisp_dm_iteration2_ameliorations :
LightGBM, sans prix de référence, avec la date de vente et le DPE (étiquette, consommation,
année de construction), nettoyage par les seules règles métier, périmètre de 15 km autour du
centre de Limoges. Deux LightGBM « quantile » (10 % et 90 %) donnent la fourchette.

Ajout pour le déploiement : une contrainte de monotonie (une étiquette moins bonne ne peut pas
augmenter le prix). Cette configuration est d'abord évaluée en apprenant jusqu'à fin 2025 et en
testant sur le 1er semestre 2026, puis réentraînée sur toutes les ventes (07/2021 – 06/2026).

    python scripts/train_iteration2.py        # construit models/iteration2/appartement.joblib
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import config
from .features import Preprocessor, apply_rules

DIR = config.ROOT / "models" / "iteration2"
FILE = DIR / "appartement.joblib"
CENTRE = (45.830, 1.259)          # centre-ville de Limoges (hôtel de ville, coordonnées approchées)
RAYON_KM = 15
BASE = ["surface_reelle_bati", "nombre_pieces_principales", "surface_par_piece",
        "nb_dependances", "latitude", "longitude", "n_ventes_commune", "mois"]
DPE = ["dpe_etiquette", "dpe_conso", "annee_construction"]
COLS = BASE + DPE
ETIQUETTES = "ABCDEFG"
DPE_FILE = config.ROOT / "data" / "external" / "dpe_appartements_ventes.csv"


def km(lat, lon):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat, lon, CENTRE[0], CENTRE[1]))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def mois(dates: pd.Series) -> pd.Series:
    d = pd.to_datetime(dates)
    return (d.dt.year - 2021) * 12 + d.dt.month - 7


@dataclass
class Iteration2Model:
    pre: Preprocessor
    models: dict                      # {"median": ..., "bas": ..., "haut": ...}
    communes: list[str]               # périmètre : Limoges et sa couronne
    mois_ref: int                     # dernier mois appris (prix « à date »)
    date_ref: str
    conso_mediane: dict               # {étiquette: consommation médiane (kWh/m²/an)}
    info: dict = field(default_factory=dict)

    def couvre(self, code_commune: str) -> bool:
        return str(code_commune) in self.communes

    def features(self, df: pd.DataFrame) -> pd.DataFrame:
        X = self.pre.transform(df)
        for c in ["mois"] + DPE:
            X[c] = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=float)
        return X[COLS]

    def predict(self, row: pd.DataFrame, etiquette: str | None = None,
                annee: float | None = None) -> dict:
        """Prix médian et fourchette 10 % – 90 % pour un appartement, au dernier mois connu."""
        r = row.copy()
        r["mois"] = self.mois_ref
        e = (etiquette or "").upper()
        r["dpe_etiquette"] = ETIQUETTES.index(e) + 1 if e in ETIQUETTES else np.nan
        r["dpe_conso"] = self.conso_mediane.get(e, np.nan)
        r["annee_construction"] = annee if annee else np.nan
        X = self.features(r)
        p = {k: float(np.exp(m.predict(X))[0]) for k, m in self.models.items()}
        bas, haut = min(p["bas"], p["median"]), max(p["haut"], p["median"])
        return {"prix": p["median"], "bas": bas, "haut": haut}


def load_apartments() -> pd.DataFrame:
    """Ventes d'appartements, règles métier seules (choix de l'itération 2), avec le DPE."""
    from .ingest import load_batches

    raw = load_batches()
    apt = raw[raw["type_local"] == "Appartement"].reset_index(drop=True)
    saved = dict(config.RULES)
    config.RULES["prix_m2_quantiles"] = (0.0, 1.0)
    try:
        clean, _ = apply_rules(apt)
    finally:
        config.RULES.update(saved)
    clean["mois"] = mois(clean["date_mutation"])
    return clean.merge(pd.read_csv(DPE_FILE), on="id_mutation", how="left")


def perimetre(df: pd.DataFrame) -> list[str]:
    c = df.groupby("code_commune")[["latitude", "longitude"]].median()
    return sorted(c.index[km(c["latitude"], c["longitude"]) <= RAYON_KM].astype(str))


def monotone() -> list[int]:
    """Contrainte métier : une étiquette moins bonne ou une consommation plus forte
    ne peut jamais augmenter le prix, toutes choses égales par ailleurs."""
    mc = [0] * len(COLS)
    mc[COLS.index("dpe_etiquette")] = mc[COLS.index("dpe_conso")] = -1
    return mc


def fit(df: pd.DataFrame, params: dict, communes: list[str], info: dict | None = None) -> Iteration2Model:
    """Apprend le modèle sur les ventes `df` (déjà limitées au périmètre)."""
    from lightgbm import LGBMRegressor

    df = df.reset_index(drop=True)
    pre = Preprocessor().fit(df.assign(prix_actualise=df["valeur_fonciere"], prix_m2_actualise=df["prix_m2"]))
    X = pre.transform(df)
    for c in ["mois"] + DPE:
        X[c] = df[c].to_numpy(dtype=float)
    X, y = X[COLS], np.log(df["valeur_fonciere"])
    # LightGBM n'accepte pas la monotonie avec l'objectif « quantile » : seule l'estimation
    # centrale est contrainte ; la fourchette est ensuite recalée autour d'elle.
    models = {"median": LGBMRegressor(**params, monotone_constraints=monotone()).fit(X, y),
              "bas": LGBMRegressor(objective="quantile", alpha=0.1, **params).fit(X, y),
              "haut": LGBMRegressor(objective="quantile", alpha=0.9, **params).fit(X, y)}
    conso = df.dropna(subset=["dpe_etiquette"]).groupby("dpe_etiquette")["dpe_conso"].median()
    return Iteration2Model(
        pre=pre, models=models, communes=communes, mois_ref=int(df["mois"].max()),
        date_ref=df["date_mutation"].max().strftime("%Y-%m"),
        conso_mediane={ETIQUETTES[int(k) - 1]: float(v) for k, v in conso.items()},
        info={**(info or {}), "ventes": len(df), "communes": len(communes)})


def save(model: Iteration2Model) -> Path:
    DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, FILE)
    (DIR / "info.json").write_text(json.dumps(
        {"date_ref": model.date_ref, "communes": model.communes, "conso_mediane": model.conso_mediane,
         **model.info}, indent=2, ensure_ascii=False))
    return FILE


_cache: dict = {}


def load() -> Iteration2Model | None:
    """Modèle de l'itération 2, ou None s'il n'est pas construit ou si LightGBM manque."""
    if not FILE.exists():
        return None
    mtime = FILE.stat().st_mtime
    if _cache.get("mtime") != mtime:
        try:
            _cache.update(model=joblib.load(FILE), mtime=mtime)
        except ImportError:
            return None
    return _cache["model"]
