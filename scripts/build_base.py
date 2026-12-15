"""Construit un lot DVF réel et le dépose dans data/incoming/ (il passera ensuite
par le pipeline comme n'importe quel lot : contrôles qualité, entraînement, déploiement).

Les ventes sont gardées dans la fenêtre `config.DVF_PERIOD` (07/2021 -> 06/2026).

    python scripts/build_base.py                  # lot v1 : DVF 07/2021 -> 12/2025 (téléchargé)
    python scripts/build_base.py --periode 2026s1 # lot v2 : DVF 1er semestre 2026
                                                  # (data/raw/dvf_<dep>_2026s1.csv.gz, cf.
                                                  #  scripts/extract_dvf_national.py)
"""
import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config, dvf  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--periode", help="période déjà présente dans data/raw (ex. 2026s1) ; "
                                     "sans option : lot v1 sur les années DVF_YEARS")
    p.add_argument("--nom", help="préfixe du lot (défaut : v1, ou v2 avec --periode)")
    a = p.parse_args()
    dep = config.DEPARTEMENT

    if a.periode:
        path = config.RAW_DIR / f"dvf_{dep}_{a.periode}.csv.gz"
        if not path.exists():
            sys.exit(f"{path} absent : lancez d'abord scripts/extract_dvf_national.py")
        paths, prefix = [path], a.nom or "v2"
    else:
        paths, prefix = dvf.download(), a.nom or "v1"

    raw = dvf.load_raw(paths)
    logging.info("DVF brut : %d lignes x %d colonnes", *raw.shape)
    clean = dvf.clean_raw(raw)
    start, end = config.DVF_PERIOD
    d = pd.to_datetime(clean["date_mutation"])
    keep = (d >= start) & (d <= end)
    logging.info("Fenêtre %s -> %s : %d ventes gardées, %d hors fenêtre",
                 start, end, int(keep.sum()), int((~keep).sum()))
    clean, d = clean[keep], d[keep]

    def tag(x):
        return f"{x.year}s{1 if x.month <= 6 else 2}"
    span = tag(d.min()) if tag(d.min()) == tag(d.max()) else f"{tag(d.min())}_{tag(d.max())}"
    out = config.INCOMING_DIR / f"{prefix}_dvf_{dep}_{span}.csv.gz"
    config.INCOMING_DIR.mkdir(parents=True, exist_ok=True)
    clean.to_csv(out, index=False)
    logging.info("Lot %s : %d ventes (%s -> %s) -> %s", prefix, len(clean),
                 d.min().date(), d.max().date(), out.relative_to(config.ROOT))


if __name__ == "__main__":
    main()
