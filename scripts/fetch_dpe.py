"""Télécharge les DPE des appartements du département depuis l'API de l'ADEME.

Source : « DPE Logements existants (depuis juillet 2021) », data.ademe.fr
(jeu dpe03existant, données ouvertes). Sortie : data/raw/dpe_<dep>_appartements.csv.gz
(non versionné : le fichier contient des adresses).

    python scripts/fetch_dpe.py
"""
from __future__ import annotations

import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config  # noqa: E402

API = "https://data.ademe.fr/data-fair/api/v1/datasets/dpe03existant/lines"
FIELDS = [
    "identifiant_ban", "code_insee_ban", "numero_voie_ban", "nom_rue_ban",
    "surface_habitable_logement", "etiquette_dpe", "etiquette_ges",
    "conso_5_usages_par_m2_ep", "annee_construction", "periode_construction",
    "date_etablissement_dpe", "numero_etage_appartement",
]


def get(url: str) -> dict:
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return json.load(r)
        except Exception as exc:  # réseau : on réessaie
            wait = 2 ** attempt
            print(f"  erreur {exc!r}, nouvel essai dans {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"échec : {url}")


def main() -> None:
    params = {"size": 10000, "code_departement_ban_eq": config.DEPARTEMENT,
              "type_batiment_eq": "appartement", "select": ",".join(FIELDS)}
    url = API + "?" + urllib.parse.urlencode(params)
    rows, total = [], None
    while url:
        page = get(url)
        total = page.get("total", total)
        rows += page["results"]
        print(f"{len(rows)} / {total}")
        url = page.get("next") if page["results"] else None
    df = pd.DataFrame(rows).drop(columns=["_score"], errors="ignore")
    out = config.RAW_DIR / f"dpe_{config.DEPARTEMENT}_appartements.csv.gz"
    df.to_csv(out, index=False)
    print(f"{len(df)} DPE -> {out}")


if __name__ == "__main__":
    main()
