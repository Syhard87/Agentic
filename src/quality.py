"""Contrôles qualité d'un lot de données (étape 2 du pipeline).

Trois niveaux :
1. schéma   : colonnes obligatoires présentes et typables -> sinon lot REJETÉ ;
2. lignes   : valeurs manquantes / invalides / hors zone / doublons -> lignes
              mises en QUARANTAINE ; si trop nombreuses, lot REJETÉ ;
3. lot      : dérive du prix/m² médian par rapport aux données existantes ->
              AVERTISSEMENT (n'empêche pas l'entraînement).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config


class SchemaError(ValueError):
    pass


@dataclass
class QualityReport:
    batch: str
    n_rows: int = 0
    n_valid: int = 0
    n_quarantined: int = 0
    reasons: dict = field(default_factory=dict)
    missing_rate: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)
    accepted: bool = False
    date_min: str | None = None
    date_max: str | None = None

    def to_dict(self):
        return self.__dict__.copy()


def coerce_schema(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in config.BATCH_COLUMNS if c not in df.columns]
    if missing:
        raise SchemaError(f"Colonnes manquantes : {missing}")
    df = df[config.BATCH_COLUMNS].copy()
    for col, kind in config.BATCH_SCHEMA.items():
        if kind == "float":
            df[col] = pd.to_numeric(df[col], errors="coerce")
        elif kind == "date":
            df[col] = pd.to_datetime(df[col], errors="coerce")
        else:
            df[col] = df[col].astype("string").str.strip()
    # codes INSEE / postaux : 5 caractères
    df["code_postal"] = df["code_postal"].str.replace(r"\.0$", "", regex=True).str.zfill(5)
    df["code_commune"] = df["code_commune"].str.zfill(5)
    return df


def check_batch(df: pd.DataFrame, name: str, existing: pd.DataFrame | None = None):
    """Retourne (lignes valides, lignes en quarantaine, rapport)."""
    rep = QualityReport(batch=name, n_rows=len(df))
    df = coerce_schema(df)
    rep.missing_rate = {c: round(float(v), 4) for c, v in df.isna().mean().items()}

    q = config.QUALITY
    checks = {
        "id_manquant": df["id_mutation"].isna(),
        "date_invalide": df["date_mutation"].isna(),
        "type_inconnu": ~df["type_local"].isin(config.TYPES_LOCAL),
        "prix_manquant_ou_negatif": ~(df["valeur_fonciere"] > 0),
        "surface_manquante_ou_nulle": ~(df["surface_reelle_bati"] > 0),
        "pieces_invalides": df["nombre_pieces_principales"].isna()
                            | (df["nombre_pieces_principales"] < 0),
        "terrain_negatif": df["surface_terrain"] < 0,
        "hors_departement": ~df["code_commune"].fillna("").str.startswith(config.DEPARTEMENT),
        "coordonnees_hors_zone": df["latitude"].notna() & (
            ~df["latitude"].between(*q["lat_range"]) | ~df["longitude"].between(*q["lon_range"])),
        "doublon_dans_lot": df["id_mutation"].duplicated(keep="first"),
    }
    if existing is not None and len(existing):
        checks["deja_ingere"] = df["id_mutation"].isin(existing["id_mutation"])

    bad = pd.Series(False, index=df.index)
    reason = pd.Series("", index=df.index, dtype="object")
    for k, mask in checks.items():
        mask = mask.fillna(True)
        rep.reasons[k] = int(mask.sum())
        reason[mask & ~bad] = k
        bad |= mask

    valid, quarantined = df[~bad].copy(), df[bad].assign(motif=reason[bad])
    rep.n_valid, rep.n_quarantined = len(valid), len(quarantined)
    if len(valid):
        rep.date_min = str(valid["date_mutation"].min().date())
        rep.date_max = str(valid["date_mutation"].max().date())

    bad_rate = rep.n_quarantined / max(rep.n_rows, 1)
    rep.accepted = rep.n_valid > 0 and bad_rate <= q["max_bad_row_rate"]
    if not rep.accepted:
        rep.warnings.append(
            f"Lot rejeté : {bad_rate:.1%} de lignes invalides (max {q['max_bad_row_rate']:.0%})")

    # Dérive de distribution (avertissement seulement)
    if existing is not None and len(existing) and len(valid):
        for t in config.TYPES_LOCAL:
            a = existing[existing["type_local"] == t]
            b = valid[valid["type_local"] == t]
            if len(a) and len(b) >= 30:
                ma = np.median(a["valeur_fonciere"] / a["surface_reelle_bati"])
                mb = np.median(b["valeur_fonciere"] / b["surface_reelle_bati"])
                drift = mb / ma - 1
                if abs(drift) > q["drift_warn_rate"]:
                    rep.warnings.append(f"Dérive prix/m² {t} : {drift:+.1%}")
    return valid, quarantined, rep
