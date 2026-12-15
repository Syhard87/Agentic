"""Référentiel des rues (construit depuis DVF) : rue -> code postal et position.

L'application s'en sert pour situer un bien plus finement que le centre de la
commune : le modèle utilise la latitude, la longitude et le prix de référence
du code postal, qui changent d'une rue ou d'un quartier à l'autre.
Fichier : data/external/rues_<dep>.csv.gz, produit par scripts/build_streets.py.
"""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

import pandas as pd

from . import config

ABBR = {"BD": "Boulevard", "AV": "Avenue", "ALL": "Allée", "CHE": "Chemin", "IMP": "Impasse",
        "PL": "Place", "RTE": "Route", "SQ": "Square", "CRS": "Cours", "QUA": "Quai", "LOT": "Lotissement",
        "RES": "Résidence", "PASS": "Passage", "PAS": "Passage", "CHEM": "Chemin", "ESP": "Esplanade", "PARV": "Parvis", "TSSE": "Terrasse", "CITE": "Cité", "FG": "Faubourg", "PROM": "Promenade",
        "RPT": "Rond-point", "VLA": "Villa", "HAM": "Hameau", "LD": "Lieu-dit", "SEN": "Sentier"}
SMALL = {"de", "du", "des", "la", "le", "les", "d", "l", "et", "aux", "au", "en", "sur", "sous"}


def pretty(name: str) -> str:
    """'BD DE LA CORDERIE' -> 'Boulevard de la Corderie'."""
    words = str(name).strip().split()
    if words and words[0].upper() in ABBR:
        words[0] = ABBR[words[0].upper()]
    out = []
    for i, w in enumerate(words):
        lw = w.lower()
        out.append(lw if i > 0 and lw in SMALL else w.capitalize() if w.isupper() else w)
    return " ".join(out)


def norm(text: str) -> str:
    """Clé de recherche : minuscules, sans accents ni ponctuation."""
    t = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", " ", t).strip()


class Streets:
    def __init__(self, df: pd.DataFrame):
        df = df.copy()
        df["code_commune"] = df["code_commune"].astype(str).str.zfill(5)
        df["code_postal"] = df["code_postal"].astype(str).str.zfill(5)
        df["code_voie"] = df["code_voie"].astype(str)
        df["cle"] = df["voie"].map(norm)
        self.df = df.sort_values(["code_commune", "voie"]).reset_index(drop=True)
        self._by_commune = {c: g for c, g in self.df.groupby("code_commune")}

    def for_commune(self, code_commune: str) -> pd.DataFrame:
        return self._by_commune.get(str(code_commune).zfill(5), self.df.iloc[0:0])

    def postal_codes(self, code_commune: str) -> list[str]:
        """Codes postaux de la commune, du plus fréquent (en ventes) au moins fréquent."""
        g = self.for_commune(code_commune)
        return g.groupby("code_postal")["n_ventes"].sum().sort_values(ascending=False).index.tolist()

    def find(self, code_commune: str, rue: str = "", code_voie: str = "") -> dict | None:
        """Retrouve une rue par son code FANTOIR ou par son nom (sans tenir compte des accents)."""
        g = self.for_commune(code_commune)
        if code_voie:
            m = g[g["code_voie"] == str(code_voie)]
        else:
            key = norm(rue)
            m = g[g["cle"] == key]
            if m.empty and len(key) >= 4:  # saisie partielle : on accepte une seule rue qui contient le texte
                part = g[g["cle"].str.contains(key, regex=False)]
                m = part if len(part) == 1 else m
        if m.empty:
            return None
        r = m.sort_values("n_ventes", ascending=False).iloc[0]
        return {"code_voie": r["code_voie"], "voie": r["voie"], "code_postal": r["code_postal"],
                "latitude": float(r["latitude"]), "longitude": float(r["longitude"]), "n_ventes": int(r["n_ventes"])}


@lru_cache(maxsize=1)
def load() -> Streets | None:
    if not config.STREETS_FILE.exists():
        return None
    return Streets(pd.read_csv(config.STREETS_FILE, dtype={"code_commune": str, "code_postal": str, "code_voie": str}))
