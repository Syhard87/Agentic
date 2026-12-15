"""Construit le référentiel des rues du département depuis les fichiers DVF bruts.

Pour chaque rue (code FANTOIR) : nom, code postal le plus fréquent, position
médiane des ventes et nombre de ventes. Aucune donnée de prix ni de personne :
seulement des noms de voies et des coordonnées agrégées.

Usage : python scripts/build_streets.py   (après scripts/build_base.py)
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402
from src.streets import pretty  # noqa: E402

COLS = ["id_mutation", "date_mutation", "adresse_code_voie", "adresse_nom_voie", "code_postal", "code_commune", "latitude", "longitude"]


def main():
    files = sorted(config.RAW_DIR.glob(f"dvf_{config.DEPARTEMENT}_*.csv.gz"))
    if not files:
        sys.exit(f"Aucun fichier DVF brut dans {config.RAW_DIR} : lancez d'abord scripts/build_base.py")
    r = pd.concat([pd.read_csv(f, dtype=str, usecols=COLS) for f in files], ignore_index=True)
    r[["latitude", "longitude"]] = r[["latitude", "longitude"]].astype(float)
    r = r[r["date_mutation"].between(*config.DVF_PERIOD)]  # fenêtre 07/2021 -> 06/2026
    (la0, la1), (lo0, lo1) = config.ZONE["lat_range"], config.ZONE["lon_range"]
    r = r.dropna(subset=["adresse_code_voie", "adresse_nom_voie", "code_postal", "latitude", "longitude"])
    r = r[r["latitude"].between(la0, la1) & r["longitude"].between(lo0, lo1)]
    g = r.groupby(["code_commune", "adresse_code_voie"])
    out = pd.DataFrame({
        "voie": g["adresse_nom_voie"].agg(lambda s: s.mode().iat[0]).map(pretty),
        "code_postal": g["code_postal"].agg(lambda s: s.mode().iat[0]),
        "latitude": g["latitude"].median().round(5),
        "longitude": g["longitude"].median().round(5),
        "n_ventes": g["id_mutation"].nunique(),
    }).reset_index().rename(columns={"adresse_code_voie": "code_voie"})
    config.EXTERNAL_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(config.STREETS_FILE, index=False, compression="gzip")
    print(f"{len(out)} rues dans {out['code_commune'].nunique()} communes -> {config.STREETS_FILE}")


if __name__ == "__main__":
    main()
