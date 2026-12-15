"""Orchestrateur : nouvelles données -> qualité -> réentraînement -> évaluation
-> artefact versionné -> mise en production.

Usage :
    python -m src.pipeline run            # ne tourne que s'il y a de nouveaux lots
    python -m src.pipeline run --force    # réentraîne même sans nouveau lot
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import datetime, timezone

from . import config, ingest, registry
from .features import apply_rules, split_train_test
from .train import evaluate, train_bundle

log = logging.getLogger("pipeline")


def setup_logging(run_id: str):
    config.RUNS_DIR.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s", "%H:%M:%S")
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    for h in list(root.handlers):
        root.removeHandler(h)
    for h in (logging.StreamHandler(sys.stdout),
              logging.FileHandler(config.RUNS_DIR / f"{run_id}.log", encoding="utf-8")):
        h.setFormatter(fmt)
        root.addHandler(h)


class Step:
    def __init__(self, summary, num, name):
        self.summary, self.num, self.name = summary, num, name

    def __enter__(self):
        log.info("=" * 70)
        log.info("ÉTAPE %d — %s", self.num, self.name)
        self.t0 = time.time()

    def __exit__(self, exc_type, exc, tb):
        dt = round(time.time() - self.t0, 1)
        status = "ok" if exc is None else f"échec: {exc}"
        self.summary["steps"].append({"etape": self.num, "nom": self.name, "duree_s": dt, "statut": status})
        log.info("-> %s (%.1fs)", status, dt)


def run(force: bool = False, trigger: str = "manuel") -> dict:
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    setup_logging(run_id)
    t_start = time.time()
    s = {"run_id": run_id, "trigger": trigger, "steps": [], "status": "en_cours"}
    log.info("Pipeline %s (déclencheur : %s)", run_id, trigger)

    try:
        with Step(s, 1, "Détection / ingestion des nouvelles données"):
            files = ingest.list_incoming()
            log.info("Fichiers dans %s : %s", config.INCOMING_DIR.relative_to(config.ROOT),
                     [f.name for f in files] or "aucun")
        if not files and not force and registry.current_version():
            s["status"] = "rien_a_faire"
            log.info("Aucun nouveau lot : modèle en production inchangé (%s).", registry.current_version())
            return _finish(s, t_start)

        with Step(s, 2, "Contrôles qualité (schéma, manquants, outliers)"):
            entries = ingest.ingest_incoming()
            s["batches"] = [{"batch": e["batch"], "status": e["status"],
                             "valides": e["quality"]["n_valid"],
                             "quarantaine": e["quality"]["n_quarantined"],
                             "alertes": e["quality"]["warnings"]} for e in entries]
            data = ingest.load_batches()
            if data.empty:
                raise RuntimeError("Aucun lot de données : lancez d'abord `make data` (build DVF v1).")
            log.info("Jeu complet : %d ventes issues de %d lot(s)", len(data), data["batch"].nunique())
        if entries and not any(e["status"] == "accepted" for e in entries) and not force:
            s["status"] = "lots_rejetes"
            log.warning("Tous les nouveaux lots ont été rejetés : pas de réentraînement.")
            return _finish(s, t_start)

        version = registry.next_version()
        with Step(s, 3, "Prétraitement + (ré)entraînement"):
            clean, counts = apply_rules(data)
            log.info("Nettoyage : %s", counts)
            train, test = split_train_test(clean)
            log.info("Split : %d train / %d test", len(train), len(test))
            bundle = train_bundle(train, test, version)
            s["nettoyage"] = counts

        with Step(s, 4, "Évaluation (vs baseline et modèle en production)"):
            challenger = {t: bundle.metrics[t]["test"] for t in config.TYPES_LOCAL}
            champion_v = registry.current_version()
            champion = registry.load(champion_v)
            promote, comparison = True, {}
            for t in config.TYPES_LOCAL:
                comparison[t] = {"challenger": challenger[t],
                                 "baseline": bundle.metrics[t]["test_baseline"]}
            if champion is not None:
                champ_m = evaluate(champion, test)
                for t in config.TYPES_LOCAL:
                    comparison[t]["champion"] = champ_m[t]
                    ok = challenger[t]["rmse"] <= champ_m[t]["rmse"] * (1 + config.PROMOTION_TOLERANCE)
                    log.info("[%s] RMSE champion %s = %.0f | challenger %s = %.0f -> %s",
                             t, champion_v, champ_m[t]["rmse"], version, challenger[t]["rmse"],
                             "OK" if ok else "MOINS BON")
                    promote &= ok
            else:
                log.info("Pas de modèle en production : premier déploiement.")
            s["comparaison"] = comparison

        with Step(s, 5, "Packaging du modèle (artefact versionné)"):
            info = registry.save(bundle)
            log.info("Artefact models/registry/%s/bundle.joblib (%.1f Mo)", version, info["size_mb"])

        with Step(s, 6, "Redéploiement (mise à jour du modèle servi)"):
            if promote:
                registry.promote(version)
                log.info("Version %s promue en production (précédente : %s)", version, champion_v)
            else:
                log.warning("Version %s NON promue : %s reste en production", version, champion_v)

        s.update(status="deploye" if promote else "non_promu", version=version,
                 previous_version=champion_v, models=bundle.model_names)
        registry.record({"version": version, "run_id": run_id, "trigger": trigger,
                         "promoted": promote, "previous": champion_v,
                         "batches": bundle.data_info["batches"],
                         "test": challenger, "models": bundle.model_names})
    except Exception as e:  # noqa: BLE001
        log.exception("Échec du pipeline")
        s["status"], s["error"] = "echec", str(e)
        _finish(s, t_start)
        raise
    return _finish(s, t_start)


def _finish(s: dict, t_start: float) -> dict:
    s["duree_totale_s"] = round(time.time() - t_start, 1)
    (config.RUNS_DIR / f"{s['run_id']}.json").write_text(json.dumps(s, indent=2, ensure_ascii=False))
    (config.RUNS_DIR / "latest.json").write_text(json.dumps(s, indent=2, ensure_ascii=False))
    (config.RUNS_DIR / "latest.md").write_text(to_markdown(s))
    log.info("Statut final : %s (%.1fs)", s["status"], s["duree_totale_s"])
    return s


def to_markdown(s: dict) -> str:
    lines = [f"## Pipeline `{s['run_id']}` — **{s['status']}**", "",
             f"Déclencheur : {s['trigger']} · durée : {s.get('duree_totale_s')} s", ""]
    if s.get("version"):
        lines += [f"Version : `{s.get('previous_version')}` → `{s['version']}`", ""]
    lines += ["| # | Étape | Durée (s) | Statut |", "|---|---|---|---|"]
    lines += [f"| {x['etape']} | {x['nom']} | {x['duree_s']} | {x['statut']} |" for x in s["steps"]]
    for b in s.get("batches", []):
        lines += ["", f"Lot `{b['batch']}` : {b['status']} — {b['valides']} lignes valides, "
                      f"{b['quarantaine']} en quarantaine. {' '.join(b['alertes'])}"]
    if s.get("comparaison"):
        lines += ["", "| Type | Modèle | RMSE € | MAE € | R² |", "|---|---|---|---|---|"]
        for t, c in s["comparaison"].items():
            for k in ["baseline", "champion", "challenger"]:
                if k in c:
                    m = c[k]
                    lines.append(f"| {t} | {k} | {m['rmse']:,.0f} | {m['mae']:,.0f} | {m['r2']:.3f} |")
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--force", action="store_true")
    r.add_argument("--trigger", default="cli")
    a = p.parse_args()
    s = run(force=a.force, trigger=a.trigger)
    sys.exit(0 if s["status"] in {"deploye", "rien_a_faire", "non_promu"} else 1)


if __name__ == "__main__":
    main()
