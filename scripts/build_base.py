"""Construit le lot v1 : télécharge DVF (département de config, 2021-2025), agrège les mutations et
dépose le résultat dans data/incoming/ (il passera ensuite par le pipeline
comme n'importe quel lot : contrôles qualité, entraînement, déploiement).

    python scripts/build_base.py
"""
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config, dvf  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

if __name__ == "__main__":
    paths = dvf.download()
    raw = dvf.load_raw(paths)
    logging.info("DVF brut : %d lignes x %d colonnes", *raw.shape)
    clean = dvf.clean_raw(raw)
    config.INCOMING_DIR.mkdir(parents=True, exist_ok=True)
    years = f"{config.DVF_YEARS[0]}_{config.DVF_YEARS[-1]}"
    out = config.INCOMING_DIR / f"v1_dvf_{config.DEPARTEMENT}_{years}.csv.gz"
    clean.to_csv(out, index=False)
    logging.info("Lot v1 : %d ventes -> %s", len(clean), out.relative_to(config.ROOT))
