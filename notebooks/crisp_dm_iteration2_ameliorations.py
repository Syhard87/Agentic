# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # CRISP-DM — itération 2, partie 2 : mise en place des propositions (appartements)
#
# La partie 1 (`crisp_dm_iteration2_appartements`) a retiré les prix de référence, ajouté la date
# de vente et comparé la famille des arbres de décision. Le meilleur modèle est **LightGBM**.
#
# Cette partie met en place les autres propositions validées avec l'enseignante, **une à la fois**,
# dans l'ordre des phases CRISP-DM. Chaque étape est gardée seulement si elle améliore l'erreur
# sur la **validation** (au moins 0,5 % de RMSE en moins). Le **test** (1er semestre 2026) sert à
# mesurer l'évolution, jamais à décider.
#
# | Étape | Phase CRISP-DM | Proposition |
# |---|---|---|
# | E0 | — | Itération 1 : Lasso, prix de référence, prix actualisés |
# | E1 | — | Départ itération 2 : LightGBM, sans prix de référence, avec la date |
# | E2 | 1 · Métier | Limiter le modèle à Limoges et sa couronne |
# | E3 | 2 · Données | Ajouter le DPE (étiquette, consommation, année de construction) |
# | E4 | 3 · Préparation | Comparer les méthodes de valeurs aberrantes |
# | E5 | 3 · Préparation | Ajouter la distance au centre de Limoges |
# | E6 | 3 · Préparation | Ajouter des données synthétiques au train |
# | — | 5 · Évaluation | Fourchette de prix, erreur par zone et par tranche, interprétation |
#
# L'audit qualité et la liste des biais (phase 2) sont faits avant la modélisation.

# %%
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from scipy.stats import ks_2samp, norm
from sklearn.ensemble import IsolationForest
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Lasso
from sklearn.model_selection import ParameterGrid
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent
sys.path.insert(0, str(ROOT))
from src import config  # noqa: E402
from src.features import FEATURES, PriceIndex, Preprocessor, apply_rules  # noqa: E402
from src.ingest import load_batches  # noqa: E402
from src.train import metrics  # noqa: E402

OUT = ROOT / "reports" / "crisp_dm_it2"
OUT.mkdir(parents=True, exist_ok=True)
SEED = config.RANDOM_STATE
RNG = np.random.default_rng(SEED)
SEUIL_GAIN = 0.005          # une étape est gardée si la RMSE de validation baisse d'au moins 0,5 %
R = {}

# %% [markdown]
# ## Données

# %%
raw = load_batches().reset_index(drop=True)
apt_raw = raw[raw["type_local"] == "Appartement"].reset_index(drop=True)
clean, counts = apply_rules(apt_raw)


def add_cols(df):
    df = df.copy()
    df["mois"] = (df["date_mutation"].dt.year - 2021) * 12 + df["date_mutation"].dt.month - 7
    return df


clean = add_cols(clean)
dpe = pd.read_csv(ROOT / "data" / "external" / "dpe_appartements_ventes.csv")
clean = clean.merge(dpe, on="id_mutation", how="left")
clean["dpe_niveau"] = clean["dpe_niveau"].fillna("aucun")
print(len(apt_raw), "ventes d'appartements ->", len(clean), "après nettoyage")

# %% [markdown]
# ## Phase 2 · Audit qualité sur les six dimensions
# Livrable du cours : **règle · violations · action**, calculé sur les ventes d'appartements
# avant nettoyage.

# %%
d = apt_raw.copy()
spp = d["surface_reelle_bati"] / d["nombre_pieces_principales"].replace(0, np.nan)
dup = d.duplicated(["date_mutation", "valeur_fonciere", "surface_reelle_bati", "code_commune"]).sum()
par_mois = d.groupby(d["date_mutation"].dt.to_period("M")).size()
raw_files = sorted(config.RAW_DIR.glob(f"dvf_{config.DEPARTEMENT}_*.csv.gz"))
if raw_files:
    dv = pd.concat([pd.read_csv(f, usecols=["id_mutation", "date_mutation", "type_local"], dtype=str)
                    for f in raw_files])
    dv = dv[dv["date_mutation"].between(*config.DVF_PERIOD)]
    n_mut_apt = dv.loc[dv["type_local"] == "Appartement", "id_mutation"].nunique()
    exclues = n_mut_apt - len(apt_raw)
else:
    n_mut_apt, exclues = None, None
audit = pd.DataFrame([
    ["Exactitude", "Prix entre 15 000 et 3 000 000 €", counts["prix_hors_bornes"], "Vente retirée"],
    ["Exactitude", "Prix au m² entre 300 et 12 000 €", counts["prix_m2_hors_bornes"], "Vente retirée"],
    ["Exactitude", "Prix au m² hors des 1 % extrêmes", counts["prix_m2_quantiles_extremes"],
     "Vente retirée ; autres méthodes comparées en E4"],
    ["Complétude", "Coordonnées GPS renseignées", int(d["latitude"].isna().sum()),
     "Remplacées par le centre de la commune"],
    ["Complétude", "DPE retrouvé pour la vente ou le logement",
     int((~clean["dpe_niveau"].isin(["vente", "logement"])).sum()),
     "DPE de l'immeuble, sinon valeur manquante"],
    ["Cohérence", "Surface entre 10 et 250 m²", counts["surface_hors_bornes"], "Vente retirée"],
    ["Cohérence", "Nombre de pièces entre 1 et 12", counts["pieces_hors_bornes"], "Vente retirée"],
    ["Cohérence", "Surface par pièce entre 8 et 80 m²", int(((spp < 8) | (spp > 80)).sum()),
     "Gardées, à surveiller"],
    ["Actualité", "Mois sans aucune vente (07/2021 – 06/2026)", int((par_mois == 0).sum()), "—"],
    ["Unicité", "Identifiant de vente en double", int(d["id_mutation"].duplicated().sum()), "—"],
    ["Unicité", "Même date, prix, surface et commune", int(dup), "Gardées : lots distincts possibles"],
    ["Pertinence", "Ventes d'un seul logement (pas de lot, de local commercial, de VEFA ni d'adjudication)",
     exclues, "Exclues : hors du besoin métier"],
], columns=["Dimension", "Règle", "Violations", "Action"])
R["audit"] = audit.to_dict("records")
audit

# %% [markdown]
# ## Phase 2 · Biais
# Pour chaque biais : le constat chiffré et ce qu'on en fait. Une atténuation ne supprime jamais
# complètement un biais : ce qui reste est écrit dans la colonne « biais résiduel ».

# %%
lim_raw = apt_raw["nom_commune"].eq("Limoges")
lim = clean["nom_commune"].eq("Limoges")
ventes_commune = clean.groupby("code_commune").size()
sans_dpe = ~clean["dpe_niveau"].isin(["vente", "logement"])
an = clean["date_mutation"].dt.year
biais = pd.DataFrame([
    ["Échantillonnage", f"{lim.mean():.0%} des ventes à Limoges ; {(ventes_commune < 10).sum()} communes "
     f"sur {len(ventes_commune)} ont moins de 10 ventes", "Limiter à Limoges et sa couronne (E2)",
     "Le modèle ne vaut pas pour le rural"],
    ["Non-réponse", f"GPS manquant : {apt_raw.loc[lim_raw, 'latitude'].isna().mean():.1%} à Limoges, "
     f"{apt_raw.loc[~lim_raw, 'latitude'].isna().mean():.1%} ailleurs", "Centre de la commune",
     "Position moins précise hors Limoges"],
    ["Non-réponse", f"Sans DPE du logement : {sans_dpe[an == 2021].mean():.0%} des ventes 2021, "
     f"{sans_dpe[an >= 2024].mean():.0%} depuis 2024", "Valeur manquante gérée par LightGBM",
     "La base DPE commence en juillet 2021"],
    ["Mesure", "DVF ne dit rien de l'état ni de l'énergie du logement", "Ajout du DPE (E3)",
     "L'état intérieur reste inconnu"],
    ["Sélection", f"{exclues} ventes exclues (plusieurs logements, local commercial, VEFA…)" if exclues is not None
     else "Ventes de plusieurs logements exclues", "Périmètre écrit dans le rapport",
     "Pas d'estimation d'immeuble entier"],
    ["Survie", "Seuls les biens vendus sont observés", "Parler de prix de vente, pas de valeur",
     "Biens invendus absents"],
    ["Confirmation", "Risque de garder une étape parce qu'elle améliore le test",
     "Décision sur la validation, test utilisé pour mesurer", "—"],
], columns=["Biais", "Constat", "Atténuation", "Biais résiduel"])
R["biais"] = biais.to_dict("records")
biais

# %% [markdown]
# ## Découpage et périmètre
# Même découpage que la partie 1 : train 07/2021 – 06/2025, validation 2e semestre 2025,
# test 1er semestre 2026.
#
# **Limoges et sa couronne** : communes dont le centre est à 15 km ou moins du centre de Limoges
# (hôtel de ville, coordonnées approchées 45,830 N ; 1,259 E). Pour comparer toutes les étapes
# sur les mêmes ventes, le test et la validation sont **toujours** limités à ce périmètre.

# %%
CENTRE = (45.830, 1.259)


def km(lat, lon):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat, lon, CENTRE[0], CENTRE[1]))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


cent = clean.groupby("code_commune")[["latitude", "longitude"]].median()
PERIM = set(cent.index[km(cent["latitude"], cent["longitude"]) <= 15])
clean["perimetre"] = clean["code_commune"].isin(PERIM)


def periode(df, part):
    d = df["date_mutation"]
    return df[{"train": d < "2025-07-01", "val": (d >= "2025-07-01") & (d < "2026-01-01"),
               "test": d >= "2026-01-01"}[part]].reset_index(drop=True)


train_all, val_all, test_all = (periode(clean, p) for p in ("train", "val", "test"))
val = val_all[val_all["perimetre"]].reset_index(drop=True)
test = test_all[test_all["perimetre"]].reset_index(drop=True)
R["perimetre"] = {"communes": len(PERIM), "communes_avec_appartements": int(clean["code_commune"].nunique()),
                  "part_ventes": round(float(clean["perimetre"].mean()), 4),
                  "test": len(test), "test_hors_perimetre": int(len(test_all) - len(test)),
                  "validation": len(val)}
R["perimetre"]

# %% [markdown]
# ## Outils communs
# Variables construites sur les données d'apprentissage seulement ; LightGBM réglé sur la
# validation avec la même grille que la partie 1, puis réentraîné sur train + validation.

# %%
BASE = ["surface_reelle_bati", "nombre_pieces_principales", "surface_par_piece",
        "nb_dependances", "latitude", "longitude", "n_ventes_commune", "mois"]
DPE = ["dpe_etiquette", "dpe_conso", "annee_construction"]
LABELS = {"surface_reelle_bati": "Surface habitable", "nombre_pieces_principales": "Nombre de pièces",
          "surface_par_piece": "Surface par pièce", "nb_dependances": "Dépendances",
          "latitude": "Latitude", "longitude": "Longitude", "n_ventes_commune": "Nb ventes commune",
          "mois": "Date de vente", "dpe_etiquette": "Étiquette DPE", "dpe_conso": "Consommation DPE",
          "annee_construction": "Année de construction", "distance_centre": "Distance au centre"}
GRID = list(ParameterGrid({
    "n_estimators": [300, 600], "learning_rate": [0.03, 0.1], "num_leaves": [15, 31, 63],
    "min_child_samples": [10, 30], "subsample": [0.8], "subsample_freq": [1],
    "verbose": [-1], "random_state": [SEED]}))


def features(df, fit_df, cols):
    pre = Preprocessor().fit(fit_df.assign(prix_actualise=fit_df["valeur_fonciere"],
                                           prix_m2_actualise=fit_df["prix_m2"]))
    X = pre.transform(df)
    for c in ["mois"] + DPE:
        X[c] = df[c].to_numpy(dtype=float)
    X["distance_centre"] = km(X["latitude"].to_numpy(), X["longitude"].to_numpy())
    return X[cols]


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def lgbm(tr, cols, augment=None, params=None):
    """Règle sur la validation, réentraîne sur train + validation, évalue sur le test."""
    Xtr, ytr = features(tr, tr, cols), np.log(tr["valeur_fonciere"])
    if augment:
        Xtr, ytr = augment(Xtr, ytr)
    Xva, yva = features(val, tr, cols), np.log(val["valeur_fonciere"])
    scores = [(rmse(yva, LGBMRegressor(**p).fit(Xtr, ytr).predict(Xva)), i)
              for i, p in enumerate([params] if params else GRID)]
    s, i = min(scores)
    p = params or GRID[i]
    # réentraînement : la validation est ajoutée sur le même périmètre que le train
    full = pd.concat([tr, val_all if (~tr["perimetre"]).any() else val], ignore_index=True)
    Xf, yf = features(full, full, cols), np.log(full["valeur_fonciere"])
    if augment:
        Xf, yf = augment(Xf, yf)
    m = LGBMRegressor(**p).fit(Xf, yf)
    pred = np.exp(m.predict(features(test, full, cols)))
    return {"val_rmse": s, "test": metrics(test["valeur_fonciere"], pred), "params": p,
            "model": m, "pred": pred, "full": full, "cols": cols}


ETAPES = []


def noter(code, nom, res, gardee, detail=""):
    t = res["test"]
    ETAPES.append({"étape": code, "proposition": nom, "val_rmse_log": round(res["val_rmse"], 4),
                   "r2": t["r2"], "erreur_mediane": t["mape_mediane"], "rmse": t["rmse"], "mae": t["mae"],
                   "gardée": gardee, "détail": detail})
    print(f"{code} {nom:45s} val {res['val_rmse']:.4f}  R² {t['r2']:.3f}  erreur {t['mape_mediane']:.1%}  "
          f"{'gardée' if gardee else 'rejetée'}  {detail}")


def mieux(new, old):
    return new["val_rmse"] < old["val_rmse"] * (1 - SEUIL_GAIN)

# %% [markdown]
# ## E0 · Itération 1 (référence)
# Lasso, variables de l'itération 1 (avec les prix de référence), cible log(prix actualisé).

# %%
cols0 = [c for c in FEATURES if c != "log_surface_terrain"]


def iteration1():
    def prep(fit_df):
        idx = PriceIndex().fit(fit_df)
        f = idx.factor(fit_df["type_local"], fit_df["date_mutation"])
        pre = Preprocessor().fit(fit_df.assign(prix_actualise=fit_df["valeur_fonciere"] * f,
                                               prix_m2_actualise=fit_df["prix_m2"] * f))
        return idx, pre

    def y(df, idx):
        return np.log(df["valeur_fonciere"] * idx.factor(df["type_local"], df["date_mutation"]))

    idx, pre = prep(train_all)
    best = min((rmse(y(val, idx), make_pipeline(StandardScaler(), Lasso(alpha=a, max_iter=50000))
                     .fit(pre.transform(train_all)[cols0], y(train_all, idx)).predict(pre.transform(val)[cols0])), a)
               for a in np.logspace(-5, -1, 17))
    full = pd.concat([train_all, val_all], ignore_index=True)
    idx, pre = prep(full)
    m = make_pipeline(StandardScaler(), Lasso(alpha=best[1], max_iter=50000)).fit(pre.transform(full)[cols0], y(full, idx))
    pred = np.exp(m.predict(pre.transform(test)[cols0])) / idx.factor(test["type_local"], test["date_mutation"])
    return {"val_rmse": best[0], "test": metrics(test["valeur_fonciere"], pred), "pred": pred}


e0 = iteration1()
noter("E0", "Itération 1 : Lasso", e0, True, "référence")

# %% [markdown]
# ## E1 · Départ de l'itération 2
# LightGBM, sans prix de référence, avec la date ; appris sur tous les appartements.

# %%
cur = lgbm(train_all, BASE)
noter("E1", "LightGBM, sans prix de référence, avec la date", cur, True, "partie 1")
TRAIN, COLS, AUG = train_all, list(BASE), None

# %% [markdown]
# ## E2 · Phase 1 : limiter à Limoges et sa couronne

# %%
train_p = train_all[train_all["perimetre"]].reset_index(drop=True)
res = lgbm(train_p, COLS)
ok = mieux(res, cur)
noter("E2", "Limiter à Limoges et sa couronne", res, ok, f"{len(train_all) - len(train_p)} ventes de train en moins")
if ok:
    cur, TRAIN = res, train_p

# %% [markdown]
# ## E3 · Phase 2 : ajouter le DPE
# Étiquette énergie (A = 1 … G = 7), consommation (kWh/m²/an) et année de construction.
# Une vente sans DPE garde des valeurs manquantes : LightGBM sait les traiter.

# %%
R["dpe_niveaux"] = clean["dpe_niveau"].value_counts(normalize=True).round(4).to_dict()
res = lgbm(TRAIN, COLS + DPE)
ok = mieux(res, cur)
noter("E3", "Ajouter le DPE", res, ok, f"DPE de la vente ou du logement : "
      f"{clean['dpe_niveau'].isin(['vente', 'logement']).mean():.0%}")
if ok:
    cur, COLS = res, COLS + DPE

# %% [markdown]
# ## E4 · Phase 3 : comparer les méthodes de valeurs aberrantes
# Les règles métier (bornes de prix, de surface, de pièces) sont toujours appliquées. On compare
# ce qui est retiré **en plus** du train, à partir du prix au m². Validation et test ne changent pas.

# %%
R0 = dict(config.RULES)
config.RULES["prix_m2_quantiles"] = (0.0, 1.0)
metier, _ = apply_rules(apt_raw)
config.RULES.update(R0)
metier = add_cols(metier).merge(dpe, on="id_mutation", how="left")
metier["perimetre"] = metier["code_commune"].isin(PERIM)
base_tr = periode(metier, "train")
if TRAIN is train_p:
    base_tr = base_tr[base_tr["perimetre"]].reset_index(drop=True)
lp = np.log(base_tr["prix_m2"])
q1, q3 = lp.quantile([0.25, 0.75])
iso = IsolationForest(contamination=0.02, random_state=SEED).fit(
    np.column_stack([lp, np.log(base_tr["surface_reelle_bati"]), base_tr["nombre_pieces_principales"]]))
qlo, qhi = base_tr["prix_m2"].quantile([0.01, 0.99])
METHODES = {
    "Quantiles 1 % – 99 % (itération 1)": base_tr["prix_m2"].between(qlo, qhi),
    "Règles métier seules": pd.Series(True, index=base_tr.index),
    "IQR (Tukey, 1,5 × écart interquartile)": lp.between(q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)),
    "z-score (|z| ≤ 3)": ((lp - lp.mean()) / lp.std()).abs() <= 3,
    "Isolation Forest (2 %)": pd.Series(iso.predict(np.column_stack([lp, np.log(base_tr["surface_reelle_bati"]),
                                                                     base_tr["nombre_pieces_principales"]])) == 1,
                                        index=base_tr.index),
}
out_res, R["valeurs_aberrantes"] = {}, {}
for nom, keep in METHODES.items():
    r = lgbm(base_tr[keep].reset_index(drop=True), COLS, params=cur["params"])
    out_res[nom] = r
    R["valeurs_aberrantes"][nom] = {"retirees": int((~keep).sum()), "val_rmse_log": round(r["val_rmse"], 4),
                                    "test_r2": r["test"]["r2"], "test_erreur": r["test"]["mape_mediane"]}
best_out = min(out_res, key=lambda k: out_res[k]["val_rmse"])
res = out_res[best_out]
ok = best_out != "Quantiles 1 % – 99 % (itération 1)" and mieux(res, cur)
noter("E4", "Méthode de valeurs aberrantes", res, ok, f"meilleure sur la validation : {best_out}")
if ok:
    cur, TRAIN = res, base_tr[METHODES[best_out]].reset_index(drop=True)
pd.DataFrame(R["valeurs_aberrantes"]).T

# %% [markdown]
# ## E5 · Phase 3 : distance au centre de Limoges

# %%
res = lgbm(TRAIN, COLS + ["distance_centre"])
ok = mieux(res, cur)
noter("E5", "Ajouter la distance au centre de Limoges", res, ok)
if ok:
    cur, COLS = res, COLS + ["distance_centre"]

# %% [markdown]
# ## E6 · Phase 3 : données synthétiques (train uniquement)
# Générateur : **copule gaussienne** (même principe que GaussianCopula de SDV). Chaque variable
# garde sa distribution, et les corrélations entre variables sont reproduites. On ajoute 50 % de
# lignes synthétiques au train ; validation et test restent 100 % réels.
#
# Contrôles du cours TDD avant de s'en servir : **fidélité** (test KS, corrélations), **utilité**
# (apprendre sur le synthétique, tester sur le réel), **confidentialité** (distance au plus proche
# vente réelle).

# %%
INTS = {"nombre_pieces_principales", "nb_dependances", "mois", "dpe_etiquette"}


def copule(X, y, n, rng):
    D = X.assign(log_prix=np.asarray(y))
    miss = {c: float(D[c].isna().mean()) for c in D}
    C = D.dropna()
    Z = norm.ppf(C.rank(method="average") / (len(C) + 1))
    cov = np.corrcoef(Z, rowvar=False)
    U = norm.cdf(rng.multivariate_normal(np.zeros(len(C.columns)), cov, size=n))
    S = pd.DataFrame({c: np.quantile(C[c].to_numpy(), U[:, j]) for j, c in enumerate(C.columns)})
    for c in S:
        if c in INTS:
            S[c] = S[c].round()
        if miss[c] > 0:
            S.loc[rng.random(n) < miss[c], c] = np.nan
    return S.drop(columns="log_prix"), S["log_prix"]


def augment(X, y):
    Xs, ys = copule(X, y, len(X) // 2, np.random.default_rng(SEED))
    return pd.concat([X, Xs], ignore_index=True), pd.concat([pd.Series(np.asarray(y)), ys], ignore_index=True)


# Contrôles sur un jeu synthétique de la taille du train
Xtr, ytr = features(TRAIN, TRAIN, COLS), np.log(TRAIN["valeur_fonciere"])
Xs, ys = copule(Xtr, ytr, len(Xtr), np.random.default_rng(SEED))
ks = {c: round(float(ks_2samp(Xtr[c].dropna(), Xs[c].dropna()).statistic), 3) for c in COLS}
corr_gap = float((Xtr.assign(y=ytr.values).corr() - Xs.assign(y=ys.values).corr()).abs().to_numpy()
                 [np.triu_indices(len(COLS) + 1, 1)].mean())
Xva, yva = features(val, TRAIN, COLS), np.log(val["valeur_fonciere"])
real = LGBMRegressor(**cur["params"]).fit(Xtr, ytr)
synth = LGBMRegressor(**cur["params"]).fit(Xs, ys)
r2 = lambda yt, yp: 1 - np.sum((yt - yp) ** 2) / np.sum((yt - yt.mean()) ** 2)  # noqa: E731
sc = StandardScaler().fit(Xtr.fillna(Xtr.median()))
nn = NearestNeighbors(n_neighbors=1).fit(sc.transform(Xtr.fillna(Xtr.median())))
dcr_synth = nn.kneighbors(sc.transform(Xs.fillna(Xtr.median())))[0].ravel()
dcr_reel = nn.kneighbors(sc.transform(Xva.fillna(Xtr.median())))[0].ravel()
R["synthetique_controles"] = {
    "ks_par_variable": ks, "ks_moyen": round(float(np.mean(list(ks.values()))), 3),
    "ecart_moyen_correlations": round(corr_gap, 3),
    "utilite_r2_val_appris_sur_reel": round(float(r2(yva, real.predict(Xva))), 3),
    "utilite_r2_val_appris_sur_synthetique": round(float(r2(yva, synth.predict(Xva))), 3),
    "distance_mediane_synthetique_au_reel": round(float(np.median(dcr_synth)), 3),
    "distance_mediane_validation_au_train": round(float(np.median(dcr_reel)), 3),
    "copies_quasi_exactes": int((dcr_synth < 1e-6).sum()),
}
print(json.dumps(R["synthetique_controles"], ensure_ascii=False, indent=1))
res = lgbm(TRAIN, COLS, augment=augment)
ok = mieux(res, cur)
noter("E6", "Ajouter 50 % de données synthétiques au train", res, ok)
if ok:
    cur, AUG = res, augment

# %% [markdown]
# ## Évolution de la précision

# %%
EV = pd.DataFrame(ETAPES)
R["etapes"] = ETAPES
R["final"] = {"cols": COLS, "params": {k: v for k, v in cur["params"].items() if k not in ("verbose", "random_state")},
              "test": cur["test"], "train": len(TRAIN), "synthetique": AUG is not None}
EV

# %% [markdown]
# ## Phase 5 · Évaluation du modèle final
# ### Fourchette de prix
# Deux LightGBM « quantile » estiment le prix bas (10 %) et le prix haut (90 %) : la vraie valeur
# devrait tomber dans la fourchette 8 fois sur 10.

# %%
full = cur["full"]
Xf, yf = features(full, full, COLS), np.log(full["valeur_fonciere"])
if AUG:
    Xf, yf = AUG(Xf, yf)
Xte = features(test, full, COLS)
qp = {k: v for k, v in cur["params"].items()}
bas = np.exp(LGBMRegressor(objective="quantile", alpha=0.1, **qp).fit(Xf, yf).predict(Xte))
haut = np.exp(LGBMRegressor(objective="quantile", alpha=0.9, **qp).fit(Xf, yf).predict(Xte))
y_te = test["valeur_fonciere"].to_numpy()
R["fourchette"] = {"couverture": round(float(((y_te >= bas) & (y_te <= haut)).mean()), 3),
                   "largeur_mediane_pct": round(float(np.median((haut - bas) / cur["pred"])), 3),
                   "exemple": {"bas": round(float(np.median(bas)), -2), "estimation": round(float(np.median(cur["pred"])), -2),
                               "haut": round(float(np.median(haut)), -2)}}
R["fourchette"]

# %% [markdown]
# ### Erreur par zone et par tranche de prix

# %%
err = pd.Series(cur["pred"] / y_te - 1)
err0 = pd.Series(e0["pred"] / y_te - 1)
zone = pd.Series(np.where(test["nom_commune"] == "Limoges", "Limoges " + test["code_postal"].astype(str),
                          "Couronne"))
zt = pd.DataFrame({"Itération 1": err0.abs().groupby(zone).median(), "Itération 2": err.abs().groupby(zone).median(),
                   "ventes": zone.value_counts()})
R["erreur_par_zone"] = zt.round(4).to_dict()
dec = pd.qcut(y_te, 10, labels=False)
R["biais_deciles"] = {"Itération 1": (err0.groupby(dec).median() * 100).round(1).tolist(),
                      "Itération 2": (err.groupby(dec).median() * 100).round(1).tolist()}
zt

# %% [markdown]
# ### Interprétation
# Importance par permutation (sur les données d'apprentissage) et effet de l'étiquette DPE :
# prix moyen prédit si tous les appartements avaient la même étiquette (et la consommation
# typique de cette étiquette), le reste étant inchangé.

# %%
m = cur["model"]
Xfit = features(full, full, COLS)
pi = permutation_importance(m, Xfit, np.log(full["valeur_fonciere"]), n_repeats=10, random_state=SEED,
                            scoring="neg_root_mean_squared_error")
imp = pd.Series(pi.importances_mean, index=COLS).sort_values()
R["importance_permutation"] = imp.round(4).to_dict()
if "dpe_etiquette" in COLS:
    # L'étiquette est calculée à partir de la consommation : on change les deux ensemble,
    # en donnant à chaque étiquette la consommation médiane des logements de cette étiquette.
    conso_med = full.groupby("dpe_etiquette")["dpe_conso"].median()
    moy = {}
    for k, lab in enumerate("ABCDEFG", start=1):
        Xk = Xfit.assign(dpe_etiquette=float(k), dpe_conso=float(conso_med[k]))
        moy[lab] = float(np.exp(m.predict(Xk)).mean())
    R["effet_etiquette_vs_D"] = {k: round((v / moy["D"] - 1) * 100, 1) for k, v in moy.items()}
    R["conso_mediane_par_etiquette"] = {lab: float(conso_med[k]) for k, lab in enumerate("ABCDEFG", start=1)}
    print(R["effet_etiquette_vs_D"])
imp.sort_values(ascending=False).round(3)

# %% [markdown]
# ## Figures

# %%
INK, MUTED, GRID_C = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#bdbdbd"
plt.rcParams.update({
    "font.size": 11, "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": GRID_C,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID_C,
    "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "figure.dpi": 200, "savefig.facecolor": "white",
})

# %%
# Évolution de l'erreur et du R² étape par étape
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
x = np.arange(len(EV))
col = [BLUE if i == 0 else (ORANGE if g else GREY) for i, g in enumerate(EV["gardée"])]
labels = [f"{e}\n{p}" for e, p in zip(EV["étape"], EV["proposition"])]
short = {"E0": "Itération 1\n(Lasso)", "E1": "LightGBM\n+ date", "E2": "Limoges\n+ couronne",
         "E3": "DPE", "E4": "Valeurs\naberrantes", "E5": "Distance\nau centre", "E6": "Données\nsynthétiques"}
for ax, k, lab, fmt, crit in [(axes[0], "erreur_mediane", "Erreur médiane sur le test", "{:.1%}", 0.20),
                             (axes[1], "r2", "R² sur le test", "{:.2f}", 0.60)]:
    ax.bar(x, EV[k], color=col, width=0.65)
    for xi, v in zip(x, EV[k]):
        ax.text(xi, v, fmt.format(v).replace(".", ","), ha="center", va="bottom", fontsize=9)
    ax.axhline(crit, color=INK, linestyle="--", linewidth=1)
    ax.set_xticks(x, [short[e] for e in EV["étape"]], fontsize=8.5)
    ax.set_title(lab)
    ax.grid(axis="x", visible=False)
axes[1].set_ylim(0, 1)
axes[0].set_ylim(0, max(EV["erreur_mediane"]) * 1.2)
from matplotlib.patches import Patch  # noqa: E402
fig.legend(handles=[Patch(color=BLUE, label="Itération 1"), Patch(color=ORANGE, label="Étape gardée"),
                    Patch(color=GREY, label="Étape rejetée (pas de gain sur la validation)")],
           loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.06, 1, 1))
fig.savefig(OUT / "evolution_precision.png")
plt.close(fig)

# %%
# Erreur par tranche de prix : itération 1 vs itération 2
fig, ax = plt.subplots(figsize=(8, 3.8))
for k, c in [("Itération 1", BLUE), ("Itération 2", ORANGE)]:
    ax.plot(np.arange(1, 11), R["biais_deciles"][k], color=c, linewidth=2, marker="o", markersize=6, label=k)
ax.axhline(0, color=MUTED, linewidth=1)
ax.set_xticks(range(1, 11))
ax.legend(frameon=False)
ax.set_xlabel("Décile du prix réel (1 = appartements les moins chers)")
ax.set_ylabel("Erreur médiane (%)")
ax.set_title("Erreur par tranche de prix (test 2026)")
fig.tight_layout()
fig.savefig(OUT / "biais_par_decile_final.png")
plt.close(fig)

# %%
# Effet de l'étiquette DPE
if "effet_etiquette_vs_D" in R:
    e = R["effet_etiquette_vs_D"]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    pal = ["#009c6d", "#52b153", "#a5cc74", "#f4e70f", "#f2a93b", "#eb6b2b", "#d7221f"]
    ax.bar(list(e), list(e.values()), color=pal)
    for i, v in enumerate(e.values()):
        ax.text(i, v + (0.3 if v >= 0 else -0.3), f"{v:+.1f} %".replace(".", ","), ha="center",
                va="bottom" if v >= 0 else "top", fontsize=9)
    ax.axhline(0, color=MUTED, linewidth=1)
    ax.set_ylim(min(e.values()) - 2.5, max(e.values()) + 2.5)
    ax.set_ylabel("Prix vs étiquette D (%)")
    ax.grid(axis="x", visible=False)
    ax.set_title("Effet de l'étiquette énergie, toutes choses égales par ailleurs")
    fig.tight_layout()
    fig.savefig(OUT / "effet_etiquette_dpe.png")
    plt.close(fig)

# %%
# Importance des variables du modèle final
fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(imp) + 1))
ax.barh([LABELS[c] for c in imp.index], imp.values, color=ORANGE, height=0.6)
ax.set_xlabel("Hausse de l'erreur (RMSE du log) quand la variable est mélangée")
ax.grid(axis="y", visible=False)
ax.set_title("Modèle final — importance des variables")
fig.tight_layout()
fig.savefig(OUT / "importance_variables_final.png")
plt.close(fig)

# %%
(OUT / "resultats_ameliorations.json").write_text(json.dumps(R, indent=2, ensure_ascii=False, default=str))
EV[["étape", "proposition", "r2", "erreur_mediane", "gardée"]]
