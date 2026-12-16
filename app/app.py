"""Application web d'estimation immobilière (département configurable).

- GET  /                     formulaire d'estimation
- POST /api/predict          API JSON -> prix estimé
- GET  /api/communes/<code>   codes postaux et rues d'une commune (pour situer le bien)
- GET  /api/model            version servie + métriques (et modèle de l'itération 2)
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

from src import config, iteration2, registry, streets  # noqa: E402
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
    st = streets.load()
    out = []
    for r in c.itertuples():
        cps = (st.postal_codes(r.code_commune) if st else []) or [r.code_postal]
        out.append({"code": r.code_commune, "nom": r.nom_commune, "cp": cps[0], "cps": cps})
    return out


def locate(bundle, code: str, payload: dict) -> dict:
    """Position du bien : la rue si on la connaît, sinon le code postal, sinon la commune."""
    com = bundle.preprocessor.communes
    st = streets.load()
    cps = (st.postal_codes(code) if st else []) or [str(com.loc[code, "code_postal"])]
    loc = {"precision": "commune", "code_postal": cps[0], "rue": None, "latitude": None, "longitude": None}
    cp = str(payload.get("code_postal") or "").strip()
    if cp:
        if cp not in cps:
            raise ValueError(f"Le code postal {cp} n'existe pas pour {com.loc[code, 'nom_commune']} "
                             f"(codes possibles : {', '.join(cps)})")
        loc.update(precision="code postal", code_postal=cp)
    rue, code_voie = str(payload.get("rue") or "").strip(), str(payload.get("code_voie") or "").strip()
    if rue or code_voie:
        s = st.find(code, rue=rue, code_voie=code_voie) if st else None
        if s is None:
            raise ValueError(f"Rue inconnue à {com.loc[code, 'nom_commune']} : {rue or code_voie}")
        loc.update(precision="rue", code_postal=s["code_postal"], rue=s["voie"],
                   latitude=s["latitude"], longitude=s["longitude"])
    return loc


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
    loc = locate(bundle, code, payload)
    row = pd.DataFrame([{
        "type_local": t,
        "surface_reelle_bati": surface,
        "nombre_pieces_principales": float(payload.get("nombre_pieces_principales", 1)),
        "surface_terrain": float(payload.get("surface_terrain") or 0) if t == "Maison" else 0.0,
        "nb_dependances": float(payload.get("nb_dependances") or 0),
        "code_commune": code,
        "code_postal": loc["code_postal"],
        "latitude": loc["latitude"], "longitude": loc["longitude"],  # None -> centre de la commune
    }])
    price = float(bundle.predict(row)[0])
    mape = bundle.metrics[t]["test"]["mape_mediane"]
    out = {
        "prix_estime": round(price, -2),
        "prix_m2": round(price / surface),
        "fourchette": [round(price * (1 - mape), -3), round(price * (1 + mape), -3)],
        "commune": com.loc[code, "nom_commune"],
        "localisation": {k: loc[k] for k in ("precision", "code_postal", "rue")},
        "modele": bundle.model_names[t],
        "version": bundle.version,
        "prix_a_date": bundle.data_info["indice_dernier_trimestre"],
    }
    if t == "Appartement":
        out["iteration2"] = predict_iteration2(row, code, payload)
    return out


def predict_iteration2(row: pd.DataFrame, code: str, payload: dict) -> dict | None:
    """Estimation du modèle de l'itération 2 (appartements de Limoges et sa couronne)."""
    m = iteration2.load()
    if m is None:
        return None
    if not m.couvre(code):
        return {"hors_zone": True}
    etiquette = str(payload.get("dpe_etiquette") or "").strip().upper() or None
    if etiquette and etiquette not in iteration2.ETIQUETTES:
        raise ValueError("L'étiquette DPE doit être une lettre de A à G")
    annee = str(payload.get("annee_construction") or "").strip()
    annee = float(annee) if annee else None
    if annee is not None and not 1700 <= annee <= 2027:
        raise ValueError("L'année de construction doit être comprise entre 1700 et 2027")
    p = m.predict(row, etiquette, annee)
    surface = float(row["surface_reelle_bati"].iloc[0])
    return {"prix_estime": round(p["prix"], -2), "prix_m2": round(p["prix"] / surface),
            "fourchette": [round(p["bas"], -3), round(p["haut"], -3)],
            "dpe_etiquette": etiquette, "annee_construction": int(annee) if annee else None,
            "prix_a_date": m.date_ref, "modele": "LightGBM + DPE (itération 2)"}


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
                           error=error, form=form, bundle=bundle, it2=iteration2.load(),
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


@app.get("/api/communes/<code>")
def api_commune(code):
    """Codes postaux et rues connues d'une commune (rues issues des ventes DVF)."""
    bundle = get_bundle()
    if bundle is None:
        abort(503)
    code = str(code).zfill(5)
    com = bundle.preprocessor.communes
    if code not in com.index:
        return jsonify({"erreur": f"Commune inconnue : {code}"}), 404
    st = streets.load()
    g = st.for_commune(code) if st else None
    rues = [] if g is None else [{"code": r.code_voie, "voie": r.voie, "cp": r.code_postal}
                                 for r in g.itertuples()]
    cps = (st.postal_codes(code) if st else []) or [str(com.loc[code, "code_postal"])]
    return jsonify({"commune": com.loc[code, "nom_commune"], "codes_postaux": cps, "rues": rues})


@app.get("/api/model")
def api_model():
    bundle = get_bundle()
    if bundle is None:
        abort(503)
    it2 = iteration2.load()
    return jsonify({"version": bundle.version, "modeles": bundle.model_names,
                    "metriques_test": {t: m["test"] for t, m in bundle.metrics.items()},
                    "donnees": bundle.data_info,
                    "iteration2": {"prix_a_date": it2.date_ref, "communes": it2.communes, **it2.info} if it2 else None})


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
