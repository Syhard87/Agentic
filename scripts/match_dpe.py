"""Relie chaque vente d'appartement (DVF) à un DPE de l'ADEME.

Clé d'adresse : code commune + code voie + numéro, au format de l'identifiant BAN du DPE
(ex. 87085_1270_00039). Seuls les DPE établis au plus tard 31 jours après la vente sont
utilisés : on n'emploie jamais une information postérieure à la vente.

Trois niveaux, du plus sûr au moins sûr :
  1. « vente »    : même adresse, surface à ±max(2 m², 5 %), DPE fait dans les 18 mois avant la vente ;
  2. « logement » : même adresse et même surface, DPE plus ancien ;
  3. « immeuble » : même adresse seulement ; médiane des DPE de l'immeuble.
Sinon : pas de DPE (valeurs manquantes).

Entrées : data/raw/dvf_<dep>_*.csv.gz (adresses), data/raw/dpe_<dep>_appartements.csv.gz
Sortie  : data/external/dpe_appartements_ventes.csv (id_mutation + variables DPE, sans adresse)

    python scripts/fetch_dpe.py && python scripts/match_dpe.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config  # noqa: E402
from src.ingest import load_batches  # noqa: E402

ETIQ = {k: i for i, k in enumerate("ABCDEFG", start=1)}          # A = 1 … G = 7
PERIODE = {"avant 1948": 1930, "1948-1974": 1961, "1975-1977": 1976, "1978-1982": 1980,
           "1983-1988": 1986, "1989-2000": 1995, "2001-2005": 2003, "2006-2012": 2009,
           "2013-2021": 2017, "après 2021": 2022}
OUT = ROOT / "data" / "external" / "dpe_appartements_ventes.csv"


def cle_dvf(df: pd.DataFrame) -> pd.Series:
    num = pd.to_numeric(df["adresse_numero"], errors="coerce").fillna(0).astype(int).astype(str).str.zfill(5)
    return df["code_commune"] + "_" + df["adresse_code_voie"].str.lower() + "_" + num


def main() -> None:
    dep = config.DEPARTEMENT
    dpe = pd.read_csv(config.RAW_DIR / f"dpe_{dep}_appartements.csv.gz",
                      dtype={"identifiant_ban": str, "code_insee_ban": str})
    dpe["cle"] = dpe["identifiant_ban"].str.lower().str.split("_").str[:3].str.join("_")
    dpe["date_dpe"] = pd.to_datetime(dpe["date_etablissement_dpe"], errors="coerce")
    dpe["etiquette"] = dpe["etiquette_dpe"].map(ETIQ)
    dpe["annee"] = dpe["annee_construction"].where(dpe["annee_construction"].between(1700, 2027))
    dpe["annee"] = dpe["annee"].fillna(dpe["periode_construction"].map(PERIODE))
    dpe = dpe.dropna(subset=["cle", "date_dpe", "etiquette"])

    cols = ["id_mutation", "type_local", "code_commune", "adresse_numero", "adresse_code_voie"]
    raw = pd.concat([pd.read_csv(f, dtype=str, usecols=cols)
                     for f in sorted(config.RAW_DIR.glob(f"dvf_{dep}_*.csv.gz"))])
    raw = raw[raw["type_local"] == "Appartement"].dropna(subset=["adresse_code_voie"])
    raw = raw.drop_duplicates("id_mutation").assign(cle=lambda d: cle_dvf(d))

    ventes = load_batches()
    ventes = ventes[ventes["type_local"] == "Appartement"][["id_mutation", "date_mutation", "surface_reelle_bati"]]
    ventes = ventes.merge(raw[["id_mutation", "cle"]], on="id_mutation", how="left")

    m = ventes.merge(dpe[["cle", "date_dpe", "surface_habitable_logement", "etiquette",
                          "conso_5_usages_par_m2_ep", "annee"]], on="cle", how="inner")
    m = m[m["date_dpe"] <= m["date_mutation"] + pd.Timedelta(days=31)]      # pas d'information future
    m["ds"] = (m["surface_habitable_logement"] - m["surface_reelle_bati"]).abs()
    m["dt"] = (m["date_mutation"] - m["date_dpe"]).dt.days.abs()
    same = m["ds"] <= np.maximum(2, 0.05 * m["surface_reelle_bati"])
    recent = (m["date_mutation"] - m["date_dpe"]).dt.days <= 548

    lvl1 = m[same & recent].sort_values(["dt", "ds"]).drop_duplicates("id_mutation").assign(dpe_niveau="vente")
    lvl2 = (m[same & ~m["id_mutation"].isin(lvl1["id_mutation"])]
            .sort_values(["ds", "dt"]).drop_duplicates("id_mutation").assign(dpe_niveau="logement"))
    done = set(lvl1["id_mutation"]) | set(lvl2["id_mutation"])
    lvl3 = (m[~m["id_mutation"].isin(done)].groupby("id_mutation")
            .agg(etiquette=("etiquette", "median"), conso_5_usages_par_m2_ep=("conso_5_usages_par_m2_ep", "median"),
                 annee=("annee", "median")).reset_index().assign(dpe_niveau="immeuble"))

    keep = ["id_mutation", "etiquette", "conso_5_usages_par_m2_ep", "annee", "dpe_niveau"]
    res = pd.concat([lvl1[keep], lvl2[keep], lvl3[keep]], ignore_index=True)
    res = res.rename(columns={"etiquette": "dpe_etiquette", "conso_5_usages_par_m2_ep": "dpe_conso",
                              "annee": "annee_construction"})
    res = ventes[["id_mutation"]].merge(res, on="id_mutation", how="left")
    res["dpe_niveau"] = res["dpe_niveau"].fillna("aucun")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT, index=False)
    print(res["dpe_niveau"].value_counts(normalize=True).round(3).to_dict())
    print(f"{len(res)} ventes -> {OUT}")


if __name__ == "__main__":
    main()
