"""Construit le modèle de l'itération 2 servi par l'application (appartements).

1. évalue la configuration servie : apprise jusqu'à fin 2025, testée sur le 1er semestre 2026 ;
2. la compare, sur les mêmes ventes, au Lasso de l'itération 1 et au modèle v001 de l'application ;
3. la réentraîne sur toutes les ventes et l'enregistre dans models/iteration2/.

Prérequis : notebooks/crisp_dm_iteration2_ameliorations exécuté (réglages retenus et score
de l'itération 1 dans reports/crisp_dm_it2/resultats_ameliorations.json).

    python scripts/train_iteration2.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import config, iteration2, registry  # noqa: E402
from src.features import apply_rules  # noqa: E402
from src.ingest import load_batches  # noqa: E402
from src.train import metrics  # noqa: E402


def main() -> None:
    res = json.loads((ROOT / "reports" / "crisp_dm_it2" / "resultats_ameliorations.json").read_text())
    params = {**res["final"]["params"], "verbose": -1, "random_state": config.RANDOM_STATE}
    e0 = next(e for e in res["etapes"] if e["étape"] == "E0")

    df = iteration2.load_apartments()
    communes = iteration2.perimetre(df)
    df = df[df["code_commune"].isin(communes)].reset_index(drop=True)

    # Test : même jeu que le notebook (ventes 2026 du périmètre, nettoyage de l'itération 1)
    raw = load_batches()
    clean, _ = apply_rules(raw[raw["type_local"] == "Appartement"].reset_index(drop=True))
    clean["mois"] = iteration2.mois(clean["date_mutation"])
    clean = clean.merge(pd.read_csv(iteration2.DPE_FILE), on="id_mutation", how="left")
    test = clean[(clean["date_mutation"] >= "2026-01-01") & clean["code_commune"].isin(communes)].reset_index(drop=True)

    m = iteration2.fit(df[df["date_mutation"] < "2026-01-01"], params, communes)
    X = m.features(test)
    pred = np.exp(m.models["median"].predict(X))
    bas, haut = np.exp(m.models["bas"].predict(X)), np.exp(m.models["haut"].predict(X))
    y = test["valeur_fonciere"].to_numpy()
    m_it2 = metrics(y, pred)
    v001 = registry.load("v001")
    m_v001 = metrics(y, v001.predict(test, at_transaction_date=True)) if v001 else None

    info = {
        "test": f"{len(test)} ventes d'appartements du 1er semestre 2026, Limoges et sa couronne",
        "comparaison": [
            {"modele": "Itération 1 · Lasso", "r2": e0["r2"], "erreur_mediane": e0["erreur_mediane"], "mae": e0["mae"]},
            *([{"modele": "Application v001 · gradient boosting", "r2": m_v001["r2"],
                "erreur_mediane": m_v001["mape_mediane"], "mae": m_v001["mae"]}] if m_v001 else []),
            {"modele": "Itération 2 · LightGBM + DPE", "r2": m_it2["r2"],
             "erreur_mediane": m_it2["mape_mediane"], "mae": m_it2["mae"]},
        ],
        "couverture_fourchette": round(float(((y >= np.minimum(bas, pred)) & (y <= np.maximum(haut, pred))).mean()), 3),
        "params": res["final"]["params"],
    }
    model = iteration2.fit(df, params, communes, info)
    out = iteration2.save(model)
    print(json.dumps(info["comparaison"], ensure_ascii=False, indent=1), info["couverture_fourchette"])
    print(f"{model.info['ventes']} ventes, {model.info['communes']} communes, prix au {model.date_ref} -> {out}")


if __name__ == "__main__":
    main()
