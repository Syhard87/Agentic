"""Packaging versionné (étape 5) et mise à jour du modèle servi (étape 6).

models/
  registry/v001/bundle.joblib   artefact (préprocesseur + indice + modèles)
  registry/v001/metrics.json    métriques + infos données
  current.json                  pointeur vers la version servie par l'app
  history.json                  historique de toutes les exécutions
"""
from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone

import joblib

from . import config
from .model import ModelBundle


def _read(path, default):
    return json.loads(path.read_text()) if path.exists() else default


def current_version() -> str | None:
    return _read(config.CURRENT_POINTER, {}).get("version")


def next_version() -> str:
    hist = _read(config.MODEL_HISTORY, [])
    n = max([int(h["version"][1:]) for h in hist] + [0]) + 1
    return f"v{n:03d}"


def load(version: str | None = None) -> ModelBundle | None:
    version = version or current_version()
    if not version:
        return None
    path = config.REGISTRY_DIR / version / "bundle.joblib"
    return joblib.load(path) if path.exists() else None


def save(bundle: ModelBundle) -> dict:
    d = config.REGISTRY_DIR / bundle.version
    d.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, d / "bundle.joblib", compress=3)
    info = {"version": bundle.version, "models": bundle.model_names,
            "metrics": bundle.metrics, "data": bundle.data_info,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "size_mb": round((d / "bundle.joblib").stat().st_size / 1e6, 2)}
    (d / "metrics.json").write_text(json.dumps(info, indent=2, ensure_ascii=False))
    return info


def record(entry: dict) -> None:
    hist = _read(config.MODEL_HISTORY, [])
    hist.append(entry)
    config.MODEL_HISTORY.write_text(json.dumps(hist, indent=2, ensure_ascii=False))


def promote(version: str) -> None:
    """Change le modèle servi : l'app recharge automatiquement le pointeur."""
    config.CURRENT_POINTER.write_text(json.dumps({
        "version": version,
        "promoted_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }, indent=2))
    prune()


def prune(keep: int = config.KEEP_VERSIONS) -> None:
    cur = current_version()
    versions = sorted(p.name for p in config.REGISTRY_DIR.glob("v*") if p.is_dir())
    for v in versions[:-keep]:
        if v != cur:
            shutil.rmtree(config.REGISTRY_DIR / v)
