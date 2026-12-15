"""Détection / ingestion des lots (étape 1 du pipeline).

- `data/incoming/*.csv[.gz]` : zone de dépôt surveillée ;
- un lot validé est déplacé dans `data/batches/` (données d'entraînement) ;
- les lignes rejetées vont dans `data/quarantine/` ;
- `data/manifest.json` trace chaque lot (hash, nb de lignes, rapport qualité).
"""
from __future__ import annotations

import hashlib
import json
import logging
import shutil
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from . import config
from .quality import check_batch, coerce_schema

log = logging.getLogger(__name__)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def read_manifest() -> dict:
    if config.DATA_MANIFEST.exists():
        return json.loads(config.DATA_MANIFEST.read_text())
    return {"batches": []}


def write_manifest(m: dict) -> None:
    config.DATA_MANIFEST.write_text(json.dumps(m, indent=2, ensure_ascii=False))


def list_incoming() -> list[Path]:
    files = sorted(config.INCOMING_DIR.glob("*.csv")) + sorted(config.INCOMING_DIR.glob("*.csv.gz"))
    return [f for f in files if not f.name.startswith(".")]


def load_batches() -> pd.DataFrame:
    """Concatène tous les lots acceptés (= jeu d'entraînement complet)."""
    files = sorted(config.BATCHES_DIR.glob("*.csv*"))
    if not files:
        return pd.DataFrame(columns=config.BATCH_COLUMNS)
    frames = []
    for f in files:
        d = coerce_schema(pd.read_csv(f, dtype=str))
        d["batch"] = f.name.split(".")[0]
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def ingest_file(path: Path, existing: pd.DataFrame) -> dict:
    name = path.name.split(".")[0]
    raw = pd.read_csv(path, dtype=str)
    valid, quarantined, rep = check_batch(raw, name, existing)
    entry = {
        "batch": name,
        "source_file": path.name,
        "sha256": _sha256(path),
        "ingested_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "quality": rep.to_dict(),
    }
    config.QUARANTINE_DIR.mkdir(parents=True, exist_ok=True)
    if len(quarantined):
        quarantined.to_csv(config.QUARANTINE_DIR / f"{name}_quarantine.csv", index=False)
    if rep.accepted:
        config.BATCHES_DIR.mkdir(parents=True, exist_ok=True)
        out = valid.copy()
        out["date_mutation"] = out["date_mutation"].dt.strftime("%Y-%m-%d")
        out.to_csv(config.BATCHES_DIR / f"{name}.csv.gz", index=False)
        path.unlink()
        entry["status"] = "accepted"
        log.info("Lot %s accepté : %d lignes valides, %d en quarantaine",
                 name, rep.n_valid, rep.n_quarantined)
    else:
        shutil.move(str(path), config.QUARANTINE_DIR / path.name)
        entry["status"] = "rejected"
        log.warning("Lot %s REJETÉ : %s", name, "; ".join(rep.warnings))
    for w in rep.warnings:
        log.warning("[%s] %s", name, w)
    return entry


def ingest_incoming() -> list[dict]:
    """Traite tous les fichiers de data/incoming/. Retourne les entrées de manifeste."""
    manifest = read_manifest()
    entries = []
    for path in list_incoming():
        existing = load_batches()
        entry = ingest_file(path, existing)
        manifest["batches"].append(entry)
        entries.append(entry)
    if entries:
        write_manifest(manifest)
    return entries
