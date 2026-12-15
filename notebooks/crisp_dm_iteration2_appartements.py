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
# # CRISP-DM — itération 2 : appartements, famille des arbres de décision
#
# Suite de l'itération 1 (régressions linéaires simple, L1, L2), sur les **appartements
# uniquement** (Haute-Vienne, DVF de juillet 2021 à juin 2026).
#
# Changements décidés à la fin de l'itération 1 :
#
# 1. **Retirer les prix de référence** de la commune et du code postal (encodages de la cible,
#    corrélés entre eux et très proches de ce que l'on cherche à prédire) ;
# 2. **Ajouter le temps** comme variable : la date de vente, en mois depuis juillet 2021.
#    À l'itération 1, le temps n'était pris en compte qu'indirectement, en actualisant les prix
#    avec un indice trimestriel ; ici, le modèle apprend lui-même l'effet de la date ;
# 3. **Tester la famille des arbres de décision** : arbre seul, Random Forest, Gradient Boosting,
#    XGBoost, LightGBM, avec un découpage **train / validation / test** dans le temps.
#
# Un seul changement est introduit à la fois, et chaque étape est comparée à l'itération 1.

# %%
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import partial_dependence, permutation_importance
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor, plot_tree
from xgboost import XGBRegressor

ROOT = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent
sys.path.insert(0, str(ROOT))
from src import config  # noqa: E402
from src.features import PriceIndex, Preprocessor, apply_rules  # noqa: E402
from src.ingest import load_batches  # noqa: E402
from src.train import metrics  # noqa: E402

OUT = ROOT / "reports" / "crisp_dm_it2"
OUT.mkdir(parents=True, exist_ok=True)
SEED = config.RANDOM_STATE
RESULTS = {}

# %% [markdown]
# ## 1. Compréhension du métier
# - **Périmètre** : appartements seulement (93 % des ventes d'appartements sont à Limoges).
# - **Objectif** : estimer le prix de vente d'un appartement à partir de ses caractéristiques,
#   de sa position et de la date.
# - **Critères de succès** (inchangés depuis l'itération 1) : erreur relative médiane ≤ 20 %
#   et R² ≥ 0,60 sur le jeu de test.
# - **Référence à battre** : Lasso de l'itération 1, R² 0,649 et 18,5 % d'erreur médiane
#   (split aléatoire).

# %%
CRITERES = {"mape_mediane_max": 0.20, "r2_min": 0.60}
RESULTS["criteres"] = CRITERES
RESULTS["iteration1_lasso_split_aleatoire"] = {"r2": 0.649, "mape_mediane": 0.185}

# %% [markdown]
# ## 2. Compréhension des données

# %%
raw = load_batches().reset_index(drop=True)
clean, counts = apply_rules(raw)
apt = clean[clean["type_local"] == "Appartement"].copy().reset_index(drop=True)
apt["mois"] = (apt["date_mutation"].dt.year - 2021) * 12 + apt["date_mutation"].dt.month - 7
RESULTS["n_appartements_brut"] = int((raw["type_local"] == "Appartement").sum())
RESULTS["n_appartements"] = len(apt)
RESULTS["part_limoges"] = round(float((apt["nom_commune"] == "Limoges").mean()), 4)
print(RESULTS["n_appartements_brut"], "->", len(apt), "appartements après nettoyage")
apt.groupby(apt["date_mutation"].dt.to_period("Q")).agg(
    ventes=("id_mutation", "size"), prix_m2_median=("prix_m2", "median")).round(0).T

# %% [markdown]
# ## 3. Préparation des données
#
# ### Découpage train / validation / test dans le temps
# Le modèle sert à estimer des ventes **futures**. On le teste donc sur la période la plus récente,
# jamais vue pendant l'apprentissage :
#
# | Jeu | Période | Rôle |
# |---|---|---|
# | Train | 07/2021 – 06/2025 | apprendre |
# | Validation | 07/2025 – 12/2025 | choisir les réglages (hyperparamètres) |
# | Test | 01/2026 – 06/2026 | score final, utilisé **une seule fois** |
#
# Une fois les réglages choisis, chaque modèle est réentraîné sur train + validation.

# %%
d = apt["date_mutation"]
train = apt[d < "2025-07-01"].reset_index(drop=True)
val = apt[(d >= "2025-07-01") & (d < "2026-01-01")].reset_index(drop=True)
test = apt[d >= "2026-01-01"].reset_index(drop=True)
train_full = pd.concat([train, val], ignore_index=True)
RESULTS["split"] = {"train": len(train), "validation": len(val), "test": len(test)}
RESULTS["split"]

# %% [markdown]
# ### Variables
# Les variables sont construites à partir du jeu d'apprentissage seulement (centroïdes,
# nombre de ventes par commune, prix de référence quand ils sont utilisés).
#
# Trois configurations, une modification à la fois :
#
# | Étape | Prix de référence commune / CP | Temps | Cible |
# |---|---|---|---|
# | 0 · Itération 1 | oui | indice de prix (actualisation) | log(prix actualisé) |
# | 1 · Sans prix de référence | **non** | indice de prix (actualisation) | log(prix actualisé) |
# | 2 · Avec le temps | non | **variable « mois »** | log(prix de vente) |

# %%
BASE = ["surface_reelle_bati", "nombre_pieces_principales", "surface_par_piece",
        "nb_dependances", "latitude", "longitude", "n_ventes_commune"]
REFS = ["prix_m2_ref_commune", "prix_m2_ref_cp"]
ETAPES = {
    "0 · Itération 1": {"cols": BASE + REFS, "temps": "indice"},
    "1 · Sans prix de référence": {"cols": BASE, "temps": "indice"},
    "2 · Avec le temps": {"cols": BASE + ["mois"], "temps": "variable"},
}
LABELS = {
    "log_prix": "log(prix)", "surface_reelle_bati": "Surface habitable",
    "nombre_pieces_principales": "Nombre de pièces", "surface_par_piece": "Surface par pièce",
    "nb_dependances": "Dépendances", "latitude": "Latitude", "longitude": "Longitude",
    "n_ventes_commune": "Nb ventes commune", "prix_m2_ref_commune": "Prix m² réf. commune",
    "prix_m2_ref_cp": "Prix m² réf. code postal", "mois": "Date de vente (mois)",
}


class Jeu:
    """Prépare X et y pour une étape, à partir d'un jeu d'apprentissage."""

    def __init__(self, fit_df, etape):
        self.e = ETAPES[etape]
        self.index = PriceIndex().fit(fit_df)
        f = self.index.factor(fit_df["type_local"], fit_df["date_mutation"])
        self.pre = Preprocessor().fit(fit_df.assign(prix_actualise=fit_df["valeur_fonciere"] * f,
                                                    prix_m2_actualise=fit_df["prix_m2"] * f))

    def X(self, df):
        X = self.pre.transform(df).assign(mois=df["mois"].to_numpy(dtype=float))
        return X[self.e["cols"]]

    def y(self, df):
        if self.e["temps"] == "indice":
            return np.log(df["valeur_fonciere"] * self.index.factor(df["type_local"], df["date_mutation"]))
        return np.log(df["valeur_fonciere"])

    def euros(self, df, pred_log):
        """Prédiction en € à la date de la vente."""
        p = np.exp(pred_log)
        if self.e["temps"] == "indice":
            p = p / self.index.factor(df["type_local"], df["date_mutation"])
        return p


# %% [markdown]
# ### Matrice de corrélation (étape 2, train)
# Les deux prix de référence ont disparu ; la date de vente apparaît.

# %%
J = Jeu(train, "2 · Avec le temps")
CORR = pd.concat([np.log(train["valeur_fonciere"]).rename("log_prix"), J.X(train)], axis=1).corr()
RESULTS["correlations"] = CORR.round(3).to_dict()
CORR.round(2)

# %% [markdown]
# ## 4. Modélisation
#
# **Modèles linéaires** (repris de l'itération 1) : LR simple, Lasso (L1), Ridge (L2).
#
# **Famille des arbres de décision** :
# - **Arbre de décision** : une suite de questions oui/non ; chaque feuille prédit la moyenne
#   des ventes qui y arrivent ;
# - **Random Forest** (bagging) : des centaines d'arbres appris sur des tirages au hasard,
#   dont on fait la moyenne ;
# - **Gradient Boosting** (boosting) : chaque arbre corrige les erreurs des précédents ;
# - **XGBoost** : boosting avec pénalités L1/L2 sur les feuilles ;
# - **LightGBM** : boosting par histogrammes, croissance feuille par feuille, très rapide.
#
# Les hyperparamètres sont choisis sur la **validation** (erreur RMSE sur le log du prix).

# %%
def lin(model):
    return lambda **p: make_pipeline(StandardScaler(), model(**p))


MODELES = {
    "LR simple (OLS)": (lin(LinearRegression), {}),
    "LR L1 (Lasso)": (lin(Lasso), {"alpha": np.logspace(-5, -1, 17), "max_iter": [50000]}),
    "LR L2 (Ridge)": (lin(Ridge), {"alpha": np.logspace(-2, 4, 25)}),
    "Arbre de décision": (DecisionTreeRegressor, {
        "max_depth": [4, 6, 8, 10, 12, None], "min_samples_leaf": [5, 10, 20, 40],
        "random_state": [SEED]}),
    "Random Forest": (RandomForestRegressor, {
        "n_estimators": [300], "max_depth": [None, 15], "min_samples_leaf": [1, 3, 10],
        "max_features": [0.33, 0.6, 1.0], "n_jobs": [-1], "random_state": [SEED]}),
    "Gradient Boosting": (GradientBoostingRegressor, {
        "n_estimators": [200, 500], "learning_rate": [0.03, 0.1], "max_depth": [3, 5],
        "subsample": [0.8], "random_state": [SEED]}),
    "XGBoost": (XGBRegressor, {
        "n_estimators": [300, 600], "learning_rate": [0.03, 0.1], "max_depth": [4, 6],
        "reg_lambda": [1, 10], "subsample": [0.8], "n_jobs": [-1], "random_state": [SEED]}),
    "LightGBM": (LGBMRegressor, {
        "n_estimators": [300, 600], "learning_rate": [0.03, 0.1], "num_leaves": [15, 31, 63],
        "min_child_samples": [10, 30], "subsample": [0.8], "subsample_freq": [1],
        "verbose": [-1], "random_state": [SEED]}),
}
ARBRES = ["Arbre de décision", "Random Forest", "Gradient Boosting", "XGBoost", "LightGBM"]


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def choisir(nom, etape):
    """Grille d'hyperparamètres : apprend sur train, note sur validation."""
    make, grid = MODELES[nom]
    j = Jeu(train, etape)
    Xtr, ytr, Xva, yva = j.X(train), j.y(train), j.X(val), j.y(val)
    best = None
    for p in ParameterGrid(grid):
        s = rmse(yva, make(**p).fit(Xtr, ytr).predict(Xva))
        if best is None or s < best[0]:
            best = (s, p)
    return best


def evaluer(nom, etape, params):
    """Réentraîne sur train + validation, évalue une seule fois sur le test."""
    make, _ = MODELES[nom]
    j = Jeu(train_full, etape)
    m = make(**params).fit(j.X(train_full), j.y(train_full))
    pred = j.euros(test, m.predict(j.X(test)))
    return m, j, pred


RESULTS["etapes"], RESULTS["params"], RESULTS["val_rmse_log"] = {}, {}, {}
FITTED, PRED = {}, {}
for etape in ETAPES:
    RESULTS["etapes"][etape], RESULTS["params"][etape], RESULTS["val_rmse_log"][etape] = {}, {}, {}
    for nom in MODELES:
        t0 = time.time()
        s, p = choisir(nom, etape)
        m, j, pred = evaluer(nom, etape, p)
        RESULTS["etapes"][etape][nom] = metrics(test["valeur_fonciere"], pred)
        RESULTS["params"][etape][nom] = {k: (float(v) if isinstance(v, (float, np.floating)) else v)
                                         for k, v in p.items() if k not in ("n_jobs", "random_state", "verbose")}
        RESULTS["val_rmse_log"][etape][nom] = round(s, 4)
        FITTED[(etape, nom)], PRED[(etape, nom)] = (m, j), pred
        print(f"{etape:28s} {nom:20s} val {s:.4f}  test {RESULTS['etapes'][etape][nom]}  {time.time() - t0:.0f}s")

# %% [markdown]
# ## 5. Évaluation
#
# ### Résultats sur le test (1er semestre 2026)

# %%
ETAPE = "2 · Avec le temps"
tab = pd.DataFrame(RESULTS["etapes"][ETAPE]).T
tab["critères"] = np.where((tab["mape_mediane"] <= CRITERES["mape_mediane_max"]) & (tab["r2"] >= CRITERES["r2_min"]),
                           "atteints", "non atteints")
BEST = tab["rmse"].idxmin()
RESULTS["meilleur_modele"] = BEST
print("Meilleur modèle (RMSE test) :", BEST)
tab

# %% [markdown]
# ### Une modification à la fois
# Effet de chaque étape pour le Lasso (meilleur modèle de l'itération 1) et pour le meilleur
# modèle de la famille des arbres.

# %%
ablation = pd.DataFrame({
    (nom, k): {e: RESULTS["etapes"][e][nom][k] for e in ETAPES}
    for nom in ["LR L1 (Lasso)", BEST] for k in ["r2", "mape_mediane"]})
RESULTS["ablation"] = {e: {nom: {k: RESULTS["etapes"][e][nom][k] for k in ["r2", "mape_mediane", "rmse"]}
                           for nom in MODELES} for e in ETAPES}
ablation

# %% [markdown]
# ### Erreur par zone et par tranche de prix

# %%
def zone(df):
    z = np.where(df["nom_commune"] == "Limoges", "Limoges " + df["code_postal"].astype(str), "Hors Limoges")
    return pd.Series(z, index=df.index)


err = {nom: pd.Series(PRED[(ETAPE, nom)] / test["valeur_fonciere"].to_numpy() - 1) for nom in ["LR L1 (Lasso)", BEST]}
z = zone(test)
par_zone = pd.DataFrame({nom: e.abs().groupby(z.to_numpy()).median() for nom, e in err.items()})
par_zone["ventes"] = z.value_counts()
RESULTS["mape_par_zone"] = par_zone.round(4).to_dict()
dec = pd.qcut(test["valeur_fonciere"], 10, labels=False).to_numpy()
par_dec = pd.DataFrame({nom: e.groupby(dec).median() for nom, e in err.items()})
RESULTS["biais_deciles"] = {k: (v * 100).round(1).tolist() for k, v in par_dec.items()}
par_zone.round(3)

# %% [markdown]
# ### Interprétation : importance des variables
# Importance par permutation : on mélange une variable et on mesure combien l'erreur augmente.
# Plus la hausse est forte, plus le modèle s'appuie sur la variable.
#
# Elle est calculée sur les données d'apprentissage (train + validation), et non sur le test :
# toutes les ventes du test datent du 1er semestre 2026, au-delà de la dernière date apprise,
# donc y mélanger la date ne change aucune prédiction et son importance y vaudrait 0.

# %%
m_best, j_best = FITTED[(ETAPE, BEST)]
Xfit = j_best.X(train_full)
pi = permutation_importance(m_best, Xfit, j_best.y(train_full), n_repeats=10, random_state=SEED,
                            scoring="neg_root_mean_squared_error")
imp = pd.Series(pi.importances_mean, index=Xfit.columns).sort_values()
RESULTS["importance_permutation"] = imp.round(4).to_dict()
imp.sort_values(ascending=False).round(3)

# %% [markdown]
# ### Effet appris de la date de vente
# Dépendance partielle : prix moyen prédit si toutes les ventes avaient eu lieu au mois m.

# %%
Xall = j_best.X(train_full)
pdp = partial_dependence(m_best, Xall, ["mois"], grid_resolution=60, kind="average")
mois_grid, pdp_log = pdp["grid_values"][0], pdp["average"][0]
effet_temps = (np.exp(pdp_log - pdp_log[0]) - 1) * 100
RESULTS["effet_temps"] = {"mois": mois_grid.round(1).tolist(), "pct_vs_juillet_2021": effet_temps.round(2).tolist()}
lasso_m, lasso_j = FITTED[(ETAPE, "LR L1 (Lasso)")]
sc, la = lasso_m[0], lasso_m[-1]
k = list(lasso_j.X(test).columns).index("mois")
RESULTS["lasso_effet_par_an_pct"] = round(float((np.exp(la.coef_[k] / sc.scale_[k] * 12) - 1) * 100), 2)
RESULTS["lasso_effet_par_an_pct"]

# %% [markdown]
# ## Figures

# %%
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, GREEN = "#257de0", "#f47230", "#00b894"
plt.rcParams.update({
    "font.size": 11, "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": GRID,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "figure.dpi": 200, "savefig.facecolor": "white",
})

# %%
# Matrice de corrélation (appartements, étape 2)
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

CMAP = LinearSegmentedColormap.from_list("bo", ["#1f6bc2", "#ffffff", "#f47230"])
M = CORR
n = len(M)
fig, ax = plt.subplots(figsize=(7.2, 6.4))
ax.imshow(np.ma.array(M.values, mask=np.triu(np.ones((n, n), dtype=bool), k=1)), cmap=CMAP, vmin=-1, vmax=1)
for i in range(n):
    for jj in range(i + 1):
        v = M.values[i, jj]
        lab = "1" if i == jj else f"{v:+.2f}".replace("+0.", ".").replace("-0.", "−.")
        lab = ".00" if abs(v) < 0.005 else lab
        ax.text(jj, i, lab, ha="center", va="center", fontsize=8, color="white" if abs(v) > 0.6 else INK)
names = [LABELS[c] for c in M.columns]
ax.set_xticks(range(n), names, rotation=45, ha="right", fontsize=9)
ax.set_yticks(range(n), names, fontsize=9)
ax.grid(False)
for sp in ax.spines.values():
    sp.set_visible(False)
ax.set_title("Appartements — itération 2")
fig.tight_layout()
fig.savefig(OUT / "correlations_appartements.png")
plt.close(fig)

# %%
# Comparaison des modèles sur le test (étape 2)
t = tab.sort_values("mape_mediane", ascending=False)
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
colors = [ORANGE if nom in ARBRES else BLUE for nom in t.index]
for ax, col, lab, crit, fmt in [
        (axes[0], "r2", "R² (plus haut = mieux)", CRITERES["r2_min"], "{:.2f}"),
        (axes[1], "mape_mediane", "Erreur médiane (plus bas = mieux)", CRITERES["mape_mediane_max"], "{:.1%}")]:
    ax.barh(range(len(t)), t[col], color=colors, height=0.65)
    ax.axvline(crit, color=INK, linestyle="--", linewidth=1)
    ax.annotate("critère", (crit, len(t) - 0.4), xytext=(4, 0), textcoords="offset points", fontsize=9)
    for i, v in enumerate(t[col]):
        ax.text(v, i, " " + fmt.format(v).replace(".", ","), va="center", fontsize=9)
    ax.set_xlabel(lab)
    ax.grid(axis="y", visible=False)
axes[0].set_yticks(range(len(t)), t.index)
axes[0].set_xlim(0, 1)
axes[1].set_xlim(0, max(t["mape_mediane"]) * 1.25)
axes[0].set_title("Test : ventes du 1er semestre 2026")
fig.tight_layout()
fig.savefig(OUT / "comparaison_modeles.png")
plt.close(fig)

# %%
# Une modification à la fois : Lasso vs meilleur arbre
fig, ax = plt.subplots(figsize=(8, 3.8))
x = np.arange(len(ETAPES))
for nom, c, off in [("LR L1 (Lasso)", BLUE, -0.18), (BEST, ORANGE, 0.18)]:
    v = [RESULTS["etapes"][e][nom]["mape_mediane"] * 100 for e in ETAPES]
    ax.bar(x + off, v, width=0.34, color=c, label=nom)
    for xi, vi in zip(x + off, v):
        ax.text(xi, vi + 0.3, f"{vi:.1f} %".replace(".", ","), ha="center", fontsize=9)
ax.axhline(CRITERES["mape_mediane_max"] * 100, color=INK, linestyle="--", linewidth=1)
ax.set_xticks(x, list(ETAPES))
ax.set_ylabel("Erreur médiane sur le test (%)")
ax.grid(axis="x", visible=False)
ax.set_ylim(0, 25)
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
ax.set_title("Une modification à la fois")
fig.tight_layout()
fig.savefig(OUT / "etapes.png")
plt.close(fig)

# %%
# Importance des variables (meilleur modèle)
fig, ax = plt.subplots(figsize=(7.5, 4))
ax.barh([LABELS[c] for c in imp.index], imp.values, color=ORANGE, height=0.6)
ax.set_xlabel("Hausse de l'erreur (RMSE du log) quand la variable est mélangée")
ax.grid(axis="y", visible=False)
ax.set_title(f"{BEST} — importance des variables")
fig.tight_layout()
fig.savefig(OUT / "importance_variables.png")
plt.close(fig)

# %%
# Effet de la date de vente
dates = pd.Timestamp("2021-07-01") + pd.to_timedelta(mois_grid * 30.44, unit="D")
fig, ax = plt.subplots(figsize=(8, 3.6))
ax.plot(dates, effet_temps, color=ORANGE, linewidth=2.2, label=BEST)
lasso_line = (np.exp(la.coef_[k] / sc.scale_[k] * mois_grid) - 1) * 100
ax.plot(dates, lasso_line, color=BLUE, linewidth=1.6, linestyle="--", label="Lasso (droite)")
ax.axhline(0, color=MUTED, linewidth=1)
ax.set_ylabel("Prix vs juillet 2021 (%)")
ax.legend(frameon=False)
ax.set_title("Effet de la date de vente appris par les modèles")
fig.tight_layout()
fig.savefig(OUT / "effet_temps.png")
plt.close(fig)

# %%
# Erreur par décile de prix
fig, ax = plt.subplots(figsize=(8, 3.8))
for nom, c in [("LR L1 (Lasso)", BLUE), (BEST, ORANGE)]:
    ax.plot(np.arange(1, 11), par_dec[nom] * 100, color=c, linewidth=2, marker="o", markersize=6, label=nom)
ax.axhline(0, color=MUTED, linewidth=1)
ax.set_xticks(range(1, 11))
ax.legend(frameon=False)
ax.set_xlabel("Décile du prix réel (1 = appartements les moins chers)")
ax.set_ylabel("Erreur médiane (%)")
ax.set_title("Erreur par tranche de prix (test 2026)")
fig.tight_layout()
fig.savefig(OUT / "biais_par_decile.png")
plt.close(fig)

# %%
# Un arbre de décision lisible (3 niveaux) pour illustrer le principe
jj = Jeu(train_full, ETAPE)
small = DecisionTreeRegressor(max_depth=3, min_samples_leaf=100, random_state=SEED)
Xs = jj.X(train_full)
small.fit(Xs, train_full["valeur_fonciere"])
fig, ax = plt.subplots(figsize=(15, 6))
plot_tree(small, feature_names=[LABELS[c] for c in Xs.columns], filled=True, impurity=False,
          precision=0, rounded=True, fontsize=9, ax=ax)
ax.set_title("Arbre de décision à 3 niveaux (appartements, prix en €)")
fig.tight_layout()
fig.savefig(OUT / "arbre_exemple.png")
plt.close(fig)

# %%
(OUT / "resultats.json").write_text(json.dumps(RESULTS, indent=2, ensure_ascii=False, default=float))
print(json.dumps({k: RESULTS[k] for k in ["split", "meilleur_modele", "lasso_effet_par_an_pct"]}, ensure_ascii=False))
