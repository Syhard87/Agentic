import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402
from src.features import apply_rules, is_test  # noqa: E402
from src.quality import SchemaError, check_batch  # noqa: E402


def make_batch(n=50):
    return pd.DataFrame({
        "id_mutation": [f"T-{i}" for i in range(n)],
        "date_mutation": ["2025-03-01"] * n,
        "type_local": ["Maison", "Appartement"] * (n // 2),
        "valeur_fonciere": [250_000.0] * n,
        "surface_reelle_bati": [80.0] * n,
        "nombre_pieces_principales": [4.0] * n,
        "surface_terrain": [300.0] * n,
        "nb_dependances": [0.0] * n,
        "code_postal": [config.DEPARTEMENT + "000"] * n,
        "code_commune": [config.DEPARTEMENT + "001"] * n,
        "nom_commune": ["Commune test"] * n,
        "longitude": [sum(config.ZONE["lon_range"]) / 2] * n,
        "latitude": [sum(config.ZONE["lat_range"]) / 2] * n,
    })


def test_schema_manquant_rejete():
    with pytest.raises(SchemaError):
        check_batch(make_batch().drop(columns=["surface_reelle_bati"]), "t")


def test_lignes_invalides_en_quarantaine():
    b = make_batch()
    b.loc[0, "valeur_fonciere"] = -1
    b.loc[1, "code_commune"] = "75056"
    b.loc[2, "id_mutation"] = "T-3"  # doublon
    valid, quar, rep = check_batch(b, "t")
    assert rep.n_quarantined == 3 and rep.accepted
    assert set(quar["motif"]) == {"prix_manquant_ou_negatif", "hors_departement", "doublon_dans_lot"}


def test_lot_trop_sale_rejete():
    b = make_batch()
    b.loc[:10, "surface_reelle_bati"] = None
    _, _, rep = check_batch(b, "t")
    assert not rep.accepted


def test_split_deterministe():
    ids = pd.Series([f"id{i}" for i in range(5000)])
    m1, m2 = is_test(ids), is_test(ids)
    assert (m1 == m2).all() and 0.17 < m1.mean() < 0.23


def test_regles_outliers():
    from src.quality import coerce_schema
    b = coerce_schema(make_batch(200))
    b["valeur_fonciere"] = b["valeur_fonciere"] * (1 + pd.Series(range(200)) / 1000)
    b.loc[0, "valeur_fonciere"] = 1_000  # prix aberrant
    b.loc[1, "surface_reelle_bati"] = 5  # surface aberrante
    clean, counts = apply_rules(b)
    assert counts["prix_hors_bornes"] == 1 and counts["surface_hors_bornes"] == 1
    assert "prix_m2" in clean


def test_rues_recherche_et_codes_postaux():
    from src.streets import Streets, pretty
    st = Streets(pd.DataFrame({
        "code_commune": ["87085", "87085", "87085"], "code_voie": ["0001", "0002", "0003"],
        "voie": ["Rue de Corgnac", "Boulevard de la Corderie", "Place de la République"],
        "code_postal": ["87100", "87000", "87000"],
        "latitude": [45.84, 45.83, 45.83], "longitude": [1.24, 1.25, 1.26], "n_ventes": [38, 20, 50]}))
    assert st.postal_codes("87085") == ["87000", "87100"]          # le plus fréquent d'abord
    assert st.find("87085", rue="RUE DE CORGNAC")["code_postal"] == "87100"
    assert st.find("87085", rue="place de la republique")["voie"] == "Place de la République"  # sans accents
    assert st.find("87085", rue="corderie")["code_voie"] == "0002"  # saisie partielle, une seule rue
    assert st.find("87085", rue="rue qui n'existe pas") is None
    assert pretty("BD DE LA CORDERIE") == "Boulevard de la Corderie"
