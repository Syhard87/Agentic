import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import iteration2  # noqa: E402

MODEL = Path(__file__).resolve().parents[1] / "models" / "iteration2" / "appartement.joblib"
pytestmark = pytest.mark.skipif(not MODEL.exists(), reason="modèle itération 2 absent")

ROW = pd.DataFrame([{
    "type_local": "Appartement", "surface_reelle_bati": 65.0, "nombre_pieces_principales": 3.0,
    "surface_terrain": 0.0, "nb_dependances": 0.0, "code_commune": "87085", "code_postal": "87000",
    "latitude": 45.8336, "longitude": 1.2611}])


def test_fourchette_entoure_le_prix():
    m = iteration2.load()
    out = m.predict(ROW, None, None)
    assert out["bas"] <= out["prix"] <= out["haut"]


def test_etiquette_monotone():
    m = iteration2.load()
    prix = [m.predict(ROW, e, None)["prix"] for e in "ABCDEFG"]
    assert all(a >= b for a, b in zip(prix, prix[1:]))


def test_hors_zone():
    m = iteration2.load()
    assert m.couvre("87085") and not m.couvre("87011")
