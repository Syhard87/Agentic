"""Artefact servi en production : préprocesseur + indice + 1 modèle par type de bien."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import Preprocessor, PriceIndex


class ModelBundle:
    def __init__(self, version: str, preprocessor: Preprocessor, index: PriceIndex,
                 models: dict, model_names: dict, metrics: dict, data_info: dict):
        self.version = version
        self.preprocessor = preprocessor
        self.index = index
        self.models = models            # {"Maison": estimator, "Appartement": estimator}
        self.model_names = model_names  # {"Maison": "gradient_boosting", ...}
        self.metrics = metrics
        self.data_info = data_info

    def predict(self, df: pd.DataFrame, at_transaction_date: bool = False) -> np.ndarray:
        """Prix estimé en €.

        Par défaut : prix ACTUEL (actualisé au dernier trimestre connu).
        `at_transaction_date=True` : prix ramené à la date de la vente (sert à
        évaluer et comparer des modèles sur les mêmes ventes réelles).
        """
        df = df.reset_index(drop=True)
        X = self.preprocessor.transform(df)
        pred = np.full(len(df), np.nan)
        for t, model in self.models.items():
            m = (df["type_local"] == t).to_numpy()
            if m.any():
                pred[m] = np.exp(model.predict(X[m]))  # cible = log(prix actualisé)
        if at_transaction_date:
            pred = pred / self.index.factor(df["type_local"], df["date_mutation"])
        return pred
