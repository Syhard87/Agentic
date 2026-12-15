"""(Ré)entraînement et évaluation (étapes 3-4 du pipeline).

Un modèle par type de bien (Maison / Appartement). Pour chacun, 3 candidats :
- baseline linéaire (régression linéaire sur features standardisées) ;
- Random Forest ;
- Gradient Boosting (HistGradientBoosting).
Cible : log(prix actualisé). Sélection du meilleur candidat sur un jeu de
VALIDATION interne au train, ré-entraînement sur tout le train, puis mesure
finale sur le TEST (jamais vu). Métriques en € : RMSE, MAE, R², MAPE médiane.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config
from .features import Preprocessor, PriceIndex, is_test
from .model import ModelBundle

log = logging.getLogger(__name__)


def candidates() -> dict:
    rs = config.RANDOM_STATE
    return {
        "baseline_lineaire": lambda: make_pipeline(StandardScaler(), LinearRegression()),
        "random_forest": lambda: RandomForestRegressor(
            n_estimators=100, min_samples_leaf=5, max_features=0.5,
            n_jobs=-1, random_state=rs),
        "gradient_boosting": lambda: HistGradientBoostingRegressor(
            max_iter=800, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=20,
            l2_regularization=1.0, early_stopping=True, validation_fraction=0.1,
            n_iter_no_change=30, random_state=rs),
    }


def metrics(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return {
        "rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 0),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 0),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
        "mape_mediane": round(float(np.median(np.abs(y_pred / y_true - 1))), 4),
        "n": int(len(y_true)),
    }


def _prepare(train: pd.DataFrame, index: PriceIndex) -> pd.DataFrame:
    f = index.factor(train["type_local"], train["date_mutation"])
    return train.assign(prix_actualise=train["valeur_fonciere"] * f,
                        prix_m2_actualise=train["prix_m2"] * f)


def train_bundle(train: pd.DataFrame, test: pd.DataFrame, version: str) -> ModelBundle:
    index = PriceIndex().fit(train)
    log.info("Indice de prix : %s (dernier trimestre %s)", index.source, index.last_quarter)
    train = _prepare(train, index)

    # Validation interne (hash différent de celui du test) pour choisir le modèle
    is_val = is_test(train["id_mutation"].astype(str) + "#val", share=0.15)
    tr_in, val = train[~is_val], train[is_val]
    pre_in = Preprocessor().fit(tr_in)
    pre = Preprocessor().fit(train)

    models, names, all_metrics = {}, {}, {}
    for t in config.TYPES_LOCAL:
        a, v = tr_in[tr_in["type_local"] == t], val[val["type_local"] == t]
        Xa, Xv = pre_in.transform(a), pre_in.transform(v)
        ya = np.log(a["prix_actualise"])
        val_scores = {}
        for name, make in candidates().items():
            m = make().fit(Xa, ya)
            val_scores[name] = metrics(v["prix_actualise"], np.exp(m.predict(Xv)))
            log.info("[%s] validation %-18s RMSE=%9.0f  MAE=%9.0f  R2=%.3f",
                     t, name, val_scores[name]["rmse"], val_scores[name]["mae"], val_scores[name]["r2"])
        # À 1 % de RMSE près, on préfère le Gradient Boosting (artefact ~30x plus léger)
        rf, gb = val_scores["random_forest"]["rmse"], val_scores["gradient_boosting"]["rmse"]
        best = "random_forest" if rf < gb * 0.99 else "gradient_boosting"
        full = train[train["type_local"] == t]
        Xf, yf = pre.transform(full), np.log(full["prix_actualise"])
        models[t] = candidates()[best]().fit(Xf, yf)
        baseline = candidates()["baseline_lineaire"]().fit(Xf, yf)
        names[t] = best
        all_metrics[t] = {"modele_retenu": best, "validation": val_scores,
                          "_baseline_model": baseline}
        log.info("[%s] modèle retenu : %s", t, best)

    data_info = {
        "departement": config.DEPARTEMENT, "zone": config.ZONE["nom"],
        "n_train": int(len(train)), "n_test": int(len(test)),
        "date_min": str(pd.to_datetime(train["date_mutation"]).min().date()),
        "date_max": str(pd.to_datetime(pd.concat([train, test])["date_mutation"]).max().date()),
        "batches": sorted(pd.concat([train, test])["batch"].dropna().unique().tolist()),
        "indice_source": index.source, "indice_dernier_trimestre": index.last_quarter,
    }
    bundle = ModelBundle(version, pre, index, models, names, {}, data_info)

    # Évaluation finale sur le test, en € à la date de la vente
    for t in config.TYPES_LOCAL:
        te = test[test["type_local"] == t]
        base = all_metrics[t].pop("_baseline_model")
        all_metrics[t]["test"] = metrics(te["valeur_fonciere"], bundle.predict(te, at_transaction_date=True))
        bpred = np.exp(base.predict(pre.transform(te))) / index.factor(te["type_local"], te["date_mutation"])
        all_metrics[t]["test_baseline"] = metrics(te["valeur_fonciere"], bpred)
        log.info("[%s] TEST %s RMSE=%.0f MAE=%.0f R2=%.3f | baseline RMSE=%.0f R2=%.3f",
                 t, names[t], all_metrics[t]["test"]["rmse"], all_metrics[t]["test"]["mae"],
                 all_metrics[t]["test"]["r2"], all_metrics[t]["test_baseline"]["rmse"],
                 all_metrics[t]["test_baseline"]["r2"])
    bundle.metrics = all_metrics
    return bundle


def evaluate(bundle: ModelBundle, test: pd.DataFrame) -> dict:
    """Évalue un modèle existant (ex. le champion en prod) sur un jeu de test."""
    out = {}
    for t in config.TYPES_LOCAL:
        te = test[test["type_local"] == t]
        out[t] = metrics(te["valeur_fonciere"], bundle.predict(te, at_transaction_date=True))
    return out
