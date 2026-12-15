"""Application web d'estimation immobilière (département configurable).

- GET  /                     formulaire d'estimation
- POST /api/predict          API JSON -> prix estimé
- GET  /api/model            version servie + métriques
- POST /api/pipeline/run     bouton « Relancer le pipeline » (tâche de fond)
- GET  /api/pipeline/status  état du dernier run + fin du log

Le modèle servi est lu dans models/current.json et rechargé automatiquement
dès que le pipeline promeut une nouvelle version (pas besoin de redémarrer).
"""
from __future__ import annotations

import json
import os
import sys
import threading
from pathlib import Path

import pandas as pd
from flask import Flask, abort, jsonify, render_template, request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config, registry  # noqa: E402
from src.pipeline import run as run_pipeline  # noqa: E402

app = Flask(__name__)
ADMIN_TOKEN = os.environ.get("ADMIN_TOKEN")  # protège le bouton pipeline si défini

_state = {"version": None, "bundle": None}
_lock = threading.Lock()
_pipeline = {"running": False, "last": None}


def get_bundle():
    """Recharge le bundle si le pointeur models/current.json a changé."""
    v = registry.current_version()
    with _lock:
        if v and v != _state["version"]:
            _state["bundle"], _state["version"] = registry.load(v), v
            app.logger.info("Modèle chargé : %s", v)
    return _state["bundle"]


def communes(bundle):
    c = bundle.preprocessor.communes.reset_index().sort_values("nom_commune")
    return [{"code": r.code_commune, "nom": r.nom_commune, "cp": r.code_postal}
            for r in c.itertuples()]


def predict_one(bundle, payload: dict) -> dict:
    t = payload.get("type_local")
    if t not in config.TYPES_LOCAL:
        raise ValueError("type_local doit être 'Maison' ou 'Appartement'")
    code = str(payload.get("code_commune", "")).zfill(5)
    com = bundle.preprocessor.communes
    if code not in com.index:
        raise ValueError(f"Commune inconnue : {code}")
    surface = float(payload["surface_reelle_bati"])
    if surface <= 0:
        raise ValueError("La surface doit être positive")
    row = pd.DataFrame([{
        "type_local": t,
        "surface_reelle_bati": surface,
        "nombre_pieces_principales": float(payload.get("nombre_pieces_principales", 1)),
        "surface_terrain": float(payload.get("surface_terrain") or 0) if t == "Maison" else 0.0,
        "nb_dependances": float(payload.get("nb_dependances") or 0),
        "code_commune": code,
        "code_postal": com.loc[code, "code_postal"],
        "latitude": None, "longitude": None,
    }])
    price = float(bundle.predict(row)[0])
    mape = bundle.metrics[t]["test"]["mape_mediane"]
    return {
        "prix_estime": round(price, -2),
        "prix_m2": round(price / surface),
        "fourchette": [round(price * (1 - mape), -3), round(price * (1 + mape), -3)],
        "commune": com.loc[code, "nom_commune"],
        "modele": bundle.model_names[t],
        "version": bundle.version,
        "prix_a_date": bundle.data_info["indice_dernier_trimestre"],
    }


@app.route("/", methods=["GET", "POST"])
def index():
    bundle = get_bundle()
    if bundle is None:
        return "Aucun modèle en production : lancez `make pipeline`.", 503
    result = error = None
    form = request.form.to_dict() if request.method == "POST" else {}
    if form:
        try:
            result = predict_one(bundle, form)
        except (ValueError, KeyError) as e:
            error = str(e)
    return render_template("index.html", communes=communes(bundle), result=result,
                           error=error, form=form, bundle=bundle,
                           needs_token=bool(ADMIN_TOKEN))


@app.post("/api/predict")
def api_predict():
    bundle = get_bundle()
    if bundle is None:
        abort(503)
    try:
        return jsonify(predict_one(bundle, request.get_json(force=True)))
    except (ValueError, KeyError, TypeError) as e:
        return jsonify({"erreur": str(e)}), 400


@app.get("/api/model")
def api_model():
    bundle = get_bundle()
    if bundle is None:
        abort(503)
    return jsonify({"version": bundle.version, "modeles": bundle.model_names,
                    "metriques_test": {t: m["test"] for t, m in bundle.metrics.items()},
                    "donnees": bundle.data_info})


@app.post("/api/pipeline/run")
def api_pipeline_run():
    if ADMIN_TOKEN and request.headers.get("X-Admin-Token", request.form.get("token")) != ADMIN_TOKEN:
        return jsonify({"erreur": "jeton invalide"}), 403
    if _pipeline["running"]:
        return jsonify({"statut": "déjà en cours"}), 409
    force = request.args.get("force", "0") == "1"

    def job():
        _pipeline["running"] = True
        try:
            _pipeline["last"] = run_pipeline(force=force, trigger="bouton app")
        except Exception as e:  # noqa: BLE001
            _pipeline["last"] = {"status": "echec", "error": str(e)}
        finally:
            _pipeline["running"] = False

    threading.Thread(target=job, daemon=True).start()
    return jsonify({"statut": "lancé", "force": force}), 202


@app.get("/api/pipeline/status")
def api_pipeline_status():
    latest = config.RUNS_DIR / "latest.json"
    s = json.loads(latest.read_text()) if latest.exists() else None
    log_tail = []
    if s:
        log_file = config.RUNS_DIR / f"{s['run_id']}.log"
        if log_file.exists():
            log_tail = log_file.read_text(encoding="utf-8").splitlines()[-40:]
    return jsonify({"running": _pipeline["running"], "dernier_run": s,
                    "log": log_tail, "version_servie": registry.current_version()})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
