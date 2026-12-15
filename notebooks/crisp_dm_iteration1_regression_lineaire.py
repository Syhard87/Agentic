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
# # CRISP-DM — itération 1 : régression linéaire (simple, L1, L2)
#
# Estimation du prix de vente des logements en **Haute-Vienne (87)** à partir des
# données DVF de juillet 2021 à juin 2026. Cette itération couvre les phases 1 à 5 de CRISP-DM
# (sans déploiement) avec trois modèles linéaires :
#
# - **LR simple** : régression linéaire par moindres carrés, sans pénalité ;
# - **LR L1 (Lasso)** : pénalité sur la somme des |coefficients| → sélection de variables ;
# - **LR L2 (Ridge)** : pénalité sur la somme des coefficients² → coefficients stabilisés.
#
# Un modèle séparé est entraîné pour les maisons et pour les appartements.

# %%
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LassoCV, LinearRegression, RidgeCV, lasso_path
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent
sys.path.insert(0, str(ROOT))
from src import config  # noqa: E402
from src.features import FEATURES, PriceIndex, Preprocessor, apply_rules, split_train_test  # noqa: E402
from src.ingest import load_batches  # noqa: E402
from src.train import metrics  # noqa: E402

OUT = ROOT / "reports" / "crisp_dm"
OUT.mkdir(parents=True, exist_ok=True)
RESULTS = {}
print("Département :", config.DEPARTEMENT, config.ZONE["nom"])

# %% [markdown]
# ## 2. Compréhension des données
# Les deux lots sont des données **réelles** DVF : v1 (07/2021 → 12/2025) et v2 (1er semestre 2026).

# %%
raw = load_batches()
raw = raw.reset_index(drop=True)
RESULTS["periode"] = [str(raw["date_mutation"].min().date()), str(raw["date_mutation"].max().date())]
RESULTS["n_brut"] = len(raw)
RESULTS["repartition"] = raw["type_local"].value_counts().to_dict()
RESULTS["manquants"] = {c: round(float(v), 4) for c, v in raw.isna().mean().items() if v > 0}
print(raw.shape, RESULTS["repartition"], RESULTS["manquants"])
raw.describe().T

# %% [markdown]
# ## 3. Préparation des données
# Nettoyage (règles documentées dans `src/config.py`), split 80/20 déterministe,
# actualisation des prix au dernier trimestre, features construites sur le train.

# %%
clean, counts = apply_rules(raw)
RESULTS["nettoyage"] = counts
train, test = split_train_test(clean)
index = PriceIndex().fit(train)
for d in (train, test):
    f = index.factor(d["type_local"], d["date_mutation"])
    d["prix_actualise"] = d["valeur_fonciere"] * f
    d["prix_m2_actualise"] = d["prix_m2"] * f
pre = Preprocessor().fit(train)
RESULTS["split"] = {"train": len(train), "test": len(test)}
print(counts, len(train), len(test))

LABELS = {
    "surface_reelle_bati": "Surface habitable",
    "nombre_pieces_principales": "Nombre de pièces",
    "surface_par_piece": "Surface par pièce",
    "log_surface_terrain": "Terrain (log)",
    "nb_dependances": "Dépendances",
    "latitude": "Latitude",
    "longitude": "Longitude",
    "prix_m2_ref_commune": "Prix m² réf. commune",
    "prix_m2_ref_cp": "Prix m² réf. code postal",
    "n_ventes_commune": "Nb ventes commune",
}

# %% [markdown]
# ### Multicolinéarité (VIF)
# Un VIF > 5 signale une variable largement expliquée par les autres :
# les coefficients d'une régression non pénalisée deviennent instables.

# %%
def vif(X: pd.DataFrame) -> pd.Series:
    out = {}
    for c in X.columns:
        others = X.drop(columns=c)
        if X[c].std() == 0:
            continue
        r2 = LinearRegression().fit(others, X[c]).score(others, X[c])
        out[c] = 1 / max(1 - r2, 1e-9)
    return pd.Series(out).sort_values(ascending=False)

RESULTS["vif"] = {}
for t in config.TYPES_LOCAL:
    X = pre.transform(train[train["type_local"] == t])
    X = X.loc[:, X.std() > 0]
    RESULTS["vif"][t] = vif(X).round(1).to_dict()
pd.DataFrame(RESULTS["vif"])

# %% [markdown]
# ### Matrice de corrélation
# Corrélation de Pearson entre la cible, log(prix actualisé), et les variables
# explicatives, sur le train. Elle montre les paires de variables redondantes
# (qui gonflent le VIF) et les variables les plus liées au prix.

# %%
RESULTS["correlations"] = {}
CORR = {}
for t in config.TYPES_LOCAL:
    tr = train[train["type_local"] == t]
    X = pre.transform(tr)
    X = X.loc[:, X.std() > 0]
    M = pd.concat([np.log(tr["prix_actualise"]).rename("log_prix").reset_index(drop=True),
                   X.reset_index(drop=True)], axis=1).corr()
    CORR[t] = M
    RESULTS["correlations"][t] = M.round(3).to_dict()
CORR["Maison"].round(2)

# %% [markdown]
# ## 4. Modélisation
# Cible : **log(prix actualisé)**. Les variables sont standardisées, pour que les
# coefficients soient comparables entre eux et que la pénalité traite toutes les
# variables de la même façon. Les α de Lasso et Ridge sont choisis par validation
# croisée à 5 plis sur le train.
#
# Une régression **univariée** (log prix ~ surface) sert de point de départ.

# %%
ALPHAS_L1 = np.logspace(-7, 0, 80)
ALPHAS_L2 = np.logspace(-3, 5, 60)
kf = KFold(5, shuffle=True, random_state=config.RANDOM_STATE)


def models():
    return {
        "LR univariée (surface)": make_pipeline(StandardScaler(), LinearRegression()),
        "LR simple (OLS)": make_pipeline(StandardScaler(), LinearRegression()),
        "LR L1 (Lasso)": make_pipeline(StandardScaler(), LassoCV(alphas=ALPHAS_L1, cv=kf, max_iter=20000)),
        "LR L2 (Ridge)": make_pipeline(StandardScaler(), RidgeCV(alphas=ALPHAS_L2, cv=kf)),
    }


fitted, RESULTS["metriques"], RESULTS["coefs"], RESULTS["alpha"], RESULTS["cv_r2"] = {}, {}, {}, {}, {}
for t in config.TYPES_LOCAL:
    tr, te = train[train["type_local"] == t], test[test["type_local"] == t]
    Xtr, Xte = pre.transform(tr), pre.transform(te)
    keep = Xtr.columns[Xtr.std() > 0]          # terrain constant (0) pour les appartements
    Xtr, Xte = Xtr[keep], Xte[keep]
    ytr = np.log(tr["prix_actualise"])
    f_te = index.factor(te["type_local"], te["date_mutation"])
    RESULTS["metriques"][t], RESULTS["coefs"][t], RESULTS["alpha"][t], RESULTS["cv_r2"][t] = {}, {}, {}, {}
    for name, m in models().items():
        cols = ["surface_reelle_bati"] if "univariée" in name else list(keep)
        cv = cross_val_score(m, Xtr[cols], ytr, cv=kf, scoring="r2")
        m.fit(Xtr[cols], ytr)
        pred = np.exp(m.predict(Xte[cols])) / f_te          # € à la date de la vente
        RESULTS["metriques"][t][name] = metrics(te["valeur_fonciere"], pred)
        RESULTS["cv_r2"][t][name] = [round(float(cv.mean()), 4), round(float(cv.std()), 4)]
        est = m[-1]
        RESULTS["coefs"][t][name] = dict(zip(cols, np.round(est.coef_, 4).tolist()))
        if hasattr(est, "alpha_"):
            RESULTS["alpha"][t][name] = float(est.alpha_)
        fitted[(t, name)] = (m, cols)
pd.concat({t: pd.DataFrame(v).T for t, v in RESULTS["metriques"].items()})

# %% [markdown]
# ### Référence non linéaire
# Pour situer ces modèles : le Gradient Boosting du pipeline (modèle en production),
# évalué sur le même jeu de test.

# %%
import joblib  # noqa: E402

from src import registry  # noqa: E402

gb = registry.load()
RESULTS["reference_version"] = registry.current_version()
RESULTS["reference_gb"] = {}
for t in config.TYPES_LOCAL:
    te = test[test["type_local"] == t]
    RESULTS["reference_gb"][t] = metrics(te["valeur_fonciere"], gb.predict(te, at_transaction_date=True))
RESULTS["reference_gb"]

# %% [markdown]
# ### Coefficients standardisés
# Lecture : avec une cible en log, un coefficient β signifie que **+1 écart-type**
# de la variable multiplie le prix par exp(β), toutes choses égales par ailleurs.

# %%
STD = {t: pre.transform(train[train["type_local"] == t]).std().round(2).to_dict() for t in config.TYPES_LOCAL}
RESULTS["std_features"] = STD
coef_df = {t: pd.DataFrame(RESULTS["coefs"][t]).drop(columns="LR univariée (surface)") for t in config.TYPES_LOCAL}
coef_df["Maison"].assign(effet_pct_ols=lambda d: (np.exp(d["LR simple (OLS)"]) - 1) * 100).round(3)

# %% [markdown]
# ## Figures

# %%
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
C = {"LR simple (OLS)": "#257de0", "LR L1 (Lasso)": "#f47230", "LR L2 (Ridge)": "#00b894"}
plt.rcParams.update({
    "font.size": 11, "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": GRID,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "figure.dpi": 200, "savefig.facecolor": "white",
})


def coef_chart(t):
    d = coef_df[t]
    d = d.reindex(d["LR simple (OLS)"].abs().sort_values().index)
    fig, ax = plt.subplots(figsize=(8, 0.55 * len(d) + 1.2))
    y = np.arange(len(d))
    h = 0.26
    for i, (name, c) in enumerate(C.items()):
        ax.barh(y + (1 - i) * h, d[name], height=h * 0.92, color=c, label=name.replace("LR ", ""))
    ax.set_yticks(y, [LABELS[i] for i in d.index])
    ax.axvline(0, color=MUTED, linewidth=1)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Coefficient standardisé (cible : log du prix)")
    ax.set_title(f"{t} — coefficients des trois régressions")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / f"coefs_{t.lower()}.png")
    plt.close(fig)


for t in config.TYPES_LOCAL:
    coef_chart(t)

# %%
# Chemins de régularisation (maisons) : évolution des coefficients quand α augmente
t = "Maison"
tr = train[train["type_local"] == t]
X = StandardScaler().fit_transform(pre.transform(tr))
y = np.log(tr["prix_actualise"]).to_numpy()
y = y - y.mean()
cols = FEATURES
HL = {"prix_m2_ref_commune": "#257de0", "surface_reelle_bati": "#f47230", "nombre_pieces_principales": "#00b894"}

alphas_l, coefs_l, _ = lasso_path(X, y, alphas=np.logspace(-7, 0, 100))
alphas_r = np.logspace(-2, 6, 80)
coefs_r = np.array([np.linalg.solve(X.T @ X + a * np.eye(X.shape[1]), X.T @ y) for a in alphas_r]).T
fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for ax, al, co, title, sel in [
    (axes[0], alphas_l, coefs_l, "Lasso (L1) : les coefficients s'annulent", RESULTS["alpha"][t]["LR L1 (Lasso)"]),
    (axes[1], alphas_r, coefs_r, "Ridge (L2) : les coefficients rétrécissent", RESULTS["alpha"][t]["LR L2 (Ridge)"])]:
    for j, c in enumerate(cols):
        color = HL.get(c, "#bdbdbd")
        ax.plot(al, co[j], color=color, linewidth=2 if c in HL else 1.2, zorder=3 if c in HL else 2)
    ax.set_xscale("log")
    ax.axvline(sel, color=INK, linestyle="--", linewidth=1)
    ax.annotate("α retenu (CV)", (sel, ax.get_ylim()[0]), xytext=(4, 6), textcoords="offset points",
                fontsize=9, color=INK)
    ax.set_xlabel("α (force de la pénalité)")
    ax.set_title(title, fontsize=12)
axes[0].set_ylabel("Coefficient standardisé")
for c, col in HL.items():
    axes[1].plot([], [], color=col, linewidth=2, label=LABELS[c])
axes[1].plot([], [], color="#bdbdbd", linewidth=1.2, label="autres variables")
axes[1].legend(frameon=False, fontsize=9, loc="upper right")
fig.tight_layout()
fig.savefig(OUT / "chemins_regularisation_maison.png")
plt.close(fig)

# %%
# Erreur par décile de prix réel : le modèle linéaire tire vers la moyenne
fig, ax = plt.subplots(figsize=(8, 3.8))
RESULTS["biais_deciles"] = {}
for t, c in [("Maison", "#257de0"), ("Appartement", "#f47230")]:
    te = test[test["type_local"] == t]
    m, cols_ = fitted[(t, "LR L2 (Ridge)")]
    Xte = pre.transform(te)[cols_]
    pred = np.exp(m.predict(Xte)) / index.factor(te["type_local"], te["date_mutation"])
    err = pred / te["valeur_fonciere"].to_numpy() - 1
    dec = pd.qcut(te["valeur_fonciere"], 10, labels=False)
    med = pd.Series(err).groupby(dec.to_numpy()).median() * 100
    RESULTS["biais_deciles"][t] = med.round(1).tolist()
    ax.plot(np.arange(1, 11), med.values, color=c, linewidth=2, marker="o", markersize=6, label=t)
ax.axhline(0, color=MUTED, linewidth=1)
ax.set_xticks(range(1, 11))
ax.set_xlim(0.6, 10.4)
ax.legend(frameon=False)
ax.set_xlabel("Décile du prix réel (1 = biens les moins chers)")
ax.set_ylabel("Erreur médiane (%)")
ax.set_title("Ridge : surestime les biens bon marché, sous-estime les chers")
fig.tight_layout()
fig.savefig(OUT / "biais_par_decile.png")
plt.close(fig)

# %%
# Prédit vs réel (maisons, Ridge)
t = "Maison"
te = test[test["type_local"] == t]
m, cols_ = fitted[(t, "LR L2 (Ridge)")]
pred = np.exp(m.predict(pre.transform(te)[cols_])) / index.factor(te["type_local"], te["date_mutation"])
fig, ax = plt.subplots(figsize=(5.4, 5))
ax.scatter(te["valeur_fonciere"] / 1000, pred / 1000, s=8, alpha=0.35, color="#257de0", edgecolors="none")
lim = [10, 1000]
ax.plot(lim, lim, color=INK, linewidth=1)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel("Prix réel (k€)"); ax.set_ylabel("Prix prédit (k€)")
ax.set_title("Maisons — Ridge, jeu de test")
ax.annotate("prédiction parfaite", (600, 600), xytext=(-110, 8), textcoords="offset points", fontsize=9, color=INK)
fig.tight_layout()
fig.savefig(OUT / "predit_vs_reel_maison.png")
plt.close(fig)

# %%
# Matrice de corrélation (triangle inférieur), maisons et appartements
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

CMAP = LinearSegmentedColormap.from_list("bo", ["#1f6bc2", "#ffffff", "#f47230"])
LAB = {"log_prix": "log(prix)", **LABELS}
fig, axes = plt.subplots(1, 2, figsize=(13, 6.2), gridspec_kw={"width_ratios": [11, 10]})
for ax, t in zip(axes, config.TYPES_LOCAL):
    M = CORR[t]
    n = len(M)
    mask = np.triu(np.ones((n, n), dtype=bool), k=1)
    ax.imshow(np.ma.array(M.values, mask=mask), cmap=CMAP, vmin=-1, vmax=1)
    for i in range(n):
        for j in range(i + 1):
            v = M.values[i, j]
            lab = "1" if i == j else f"{v:+.2f}".replace("+0.", ".").replace("-0.", "−.")
            lab = ".00" if abs(v) < 0.005 else lab
            ax.text(j, i, lab,
                    ha="center", va="center", fontsize=8, color="white" if abs(v) > 0.6 else INK)
    names = [LAB[c] for c in M.columns]
    ax.set_xticks(range(n), names, rotation=45, ha="right", fontsize=9)
    ax.set_yticks(range(n), names, fontsize=9)
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title(f"{t}s" if t == "Maison" else "Appartements")
fig.tight_layout()
fig.savefig(OUT / "correlations.png")
plt.close(fig)

# %%
(OUT / "resultats.json").write_text(json.dumps(RESULTS, indent=2, ensure_ascii=False, default=float))
print(json.dumps({k: RESULTS[k] for k in ["metriques", "alpha", "reference_gb"]}, indent=1, ensure_ascii=False))
