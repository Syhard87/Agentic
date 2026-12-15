"""Extrait un département d'un fichier DVF géolocalisé NATIONAL (data.gouv.fr).

Les fichiers par département de files.data.gouv.fr/geo-dvf s'arrêtent à 2025 ;
le 1er semestre 2026 n'existe qu'en fichier national. Ce script le télécharge,
garde le département voulu et écrit data/raw/dvf_<dep>_2026s1.csv.gz.

    python scripts/extract_dvf_national.py
    python scripts/extract_dvf_national.py --dep 87 --periode 2026s1 --url <autre fichier national>
    python scripts/extract_dvf_national.py --fichier full-2026-s1.csv.gz   # fichier déjà téléchargé
"""
import argparse
import shutil
import sys
import tempfile
import urllib.request
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402

URL_2026_S1 = ("https://static.data.gouv.fr/resources/demandes-de-valeurs-foncieres-geolocalisees/"
               "20261020-114825/full-2026-s1.csv.gz")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dep", default=config.DEPARTEMENT)
    p.add_argument("--periode", default="2026s1")
    p.add_argument("--url", default=URL_2026_S1)
    p.add_argument("--fichier", help="fichier national déjà téléchargé (par exemple avec le navigateur)")
    a = p.parse_args()
    out = config.RAW_DIR / f"dvf_{a.dep}_{a.periode}.csv.gz"
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        if a.fichier:
            national = Path(a.fichier).expanduser()
            if not national.exists():
                sys.exit(f"Fichier introuvable : {national}")
        else:
            national = Path(tmp) / "national.csv.gz"
            print(f"Téléchargement du fichier national (plusieurs dizaines de Mo)…\n  {a.url}")
            with urllib.request.urlopen(a.url) as r, open(national, "wb") as f:
                shutil.copyfileobj(r, f, length=1 << 20)
        print(f"  {national.stat().st_size / 1e6:.0f} Mo. Extraction du département {a.dep}…")
        parts = [c[c["code_departement"] == a.dep]
                 for c in pd.read_csv(national, dtype=str, chunksize=500_000)]
    dep = pd.concat(parts, ignore_index=True)
    if dep.empty:
        sys.exit(f"Aucune ligne pour le département {a.dep} : vérifiez le code.")
    dep.to_csv(out, index=False, compression="gzip")
    print(f"{len(dep)} lignes, du {dep['date_mutation'].min()} au {dep['date_mutation'].max()} -> {out}")


if __name__ == "__main__":
    main()
