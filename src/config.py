"""Configuration centrale du projet (chemins, schéma, seuils).

Le département est paramétrable : variable d'environnement DEPARTEMENT
(ex. `DEPARTEMENT=87 make data`), sinon la valeur par défaut ci-dessous.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# --- Zone choisie -----------------------------------------------------------
ZONES = {
    "77": {"nom": "Seine-et-Marne", "lat_range": (48.0, 49.2), "lon_range": (2.3, 3.6)},
    "87": {"nom": "Haute-Vienne", "lat_range": (45.3, 46.5), "lon_range": (0.5, 2.0)},
}
DEPARTEMENT = os.environ.get("DEPARTEMENT", "87")
if DEPARTEMENT not in ZONES:
    raise ValueError(f"Département {DEPARTEMENT} non configuré : ajoutez-le à ZONES dans src/config.py")
ZONE = ZONES[DEPARTEMENT]
# Fenêtre DVF officielle (5 ans glissants publiés par la DGFiP) : 07/2021 -> 06/2026.
DVF_PERIOD = ("2021-07-01", "2026-06-30")
# Lot v1 (base) : fichiers annuels par département, filtrés sur la fenêtre.
DVF_YEARS = [2021, 2022, 2023, 2024, 2025]
# Lot v2 (nouvelles données réelles) : 1er semestre 2026, extrait du fichier
# national par scripts/extract_dvf_national.py -> data/raw/dvf_<dep>_2026s1.csv.gz
DVF_NEW_PERIODS = ["2026s1"]
DVF_URL = "https://files.data.gouv.fr/geo-dvf/latest/csv/{year}/departements/{dep}.csv.gz"

# --- Chemins ----------------------------------------------------------------
DATA = ROOT / "data"
RAW_DIR = DATA / "raw"              # DVF brut téléchargé (non versionné)
INCOMING_DIR = DATA / "incoming"    # zone de dépôt des nouveaux lots
BATCHES_DIR = DATA / "batches"      # lots acceptés (= données d'entraînement)
QUARANTINE_DIR = DATA / "quarantine"  # lignes rejetées par les contrôles qualité
EXTERNAL_DIR = DATA / "external"    # indices INSEE (optionnel)
INSEE_FILE = EXTERNAL_DIR / "insee_indices.csv"
STREETS_FILE = EXTERNAL_DIR / f"rues_{DEPARTEMENT}.csv.gz"  # rues DVF -> position, pour l'app
DATA_MANIFEST = DATA / "manifest.json"

MODELS_DIR = ROOT / "models"
REGISTRY_DIR = MODELS_DIR / "registry"
CURRENT_POINTER = MODELS_DIR / "current.json"
MODEL_HISTORY = MODELS_DIR / "history.json"
KEEP_VERSIONS = 3  # nb de versions de modèles conservées dans le dépôt

REPORTS_DIR = ROOT / "reports"
RUNS_DIR = REPORTS_DIR / "runs"
FIGURES_DIR = REPORTS_DIR / "figures"

# --- Schéma d'un lot "propre" (v1 DVF nettoyé, v2 généré, ...) ---------------
BATCH_SCHEMA = {
    "id_mutation": "string",
    "date_mutation": "date",
    "type_local": "string",
    "valeur_fonciere": "float",
    "surface_reelle_bati": "float",
    "nombre_pieces_principales": "float",
    "surface_terrain": "float",
    "nb_dependances": "float",
    "code_postal": "string",
    "code_commune": "string",
    "nom_commune": "string",
    "longitude": "float",
    "latitude": "float",
}
BATCH_COLUMNS = list(BATCH_SCHEMA)
TYPES_LOCAL = ["Maison", "Appartement"]

# --- Règles de nettoyage / outliers (documentées dans le README) -------------
RULES = {
    "prix_min": 15_000,
    "prix_max": 3_000_000,
    "surface_min": {"Appartement": 10, "Maison": 20},
    "surface_max": {"Appartement": 250, "Maison": 400},
    "pieces_min": 1,
    "pieces_max": 12,
    "terrain_max": 20_000,
    "prix_m2_min": 300,
    "prix_m2_max": 12_000,
    "prix_m2_quantiles": (0.01, 0.99),  # rognage par type de bien
}

# --- Contrôles qualité d'un lot entrant -------------------------------------
QUALITY = {
    "max_bad_row_rate": 0.10,     # au-delà, le lot entier est rejeté
    "drift_warn_rate": 0.20,      # alerte si le prix/m² médian dérive de +/-20 %
    "lat_range": ZONE["lat_range"],  # emprise approximative du département
    "lon_range": ZONE["lon_range"],
}

# --- Modélisation -----------------------------------------------------------
TEST_SHARE = 0.20          # split aléatoire déterministe par hash d'id_mutation
RANDOM_STATE = 42
PROMOTION_TOLERANCE = 0.05  # le challenger est promu si RMSE <= champion * 1.05
