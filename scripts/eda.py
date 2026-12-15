"""Analyse exploratoire (EDA) : génère reports/eda.md et reports/figures/*.png.

    python scripts/eda.py
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402
from src.features import apply_rules  # noqa: E402
from src.ingest import load_batches  # noqa: E402

COLORS = {"Maison": "#257de0", "Appartement": "#f47230"}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": GRID,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "figure.dpi": 150,
})
FIG = config.FIGURES_DIR
FIG.mkdir(parents=True, exist_ok=True)


def fmt_eur(x, _=None):
    return f"{x:,.0f}".replace(",", " ")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, facecolor="white")
    plt.close(fig)
    return f"figures/{name}"


raw = load_batches()
# Tous les lots sont réels (DVF 07/2021 -> 06/2026)
clean, counts = apply_rules(raw)
Z = f"{config.ZONE['nom']} ({config.DEPARTEMENT})"
years = "07/2021 – 06/2026"
md = [f"# EDA — DVF {Z}, {years}", ""]

# --- Description du jeu ------------------------------------------------------
md += ["## 1. Description", "",
       f"- Lots v1 + v2 (après agrégation des mutations) : **{len(raw):,} ventes** x {raw.shape[1]} colonnes".replace(",", " "),
       f"- Période : {raw['date_mutation'].min().date()} → {raw['date_mutation'].max().date()}",
       f"- Répartition : {raw['type_local'].value_counts().to_dict()}",
       f"- Communes : {raw['code_commune'].nunique()}", "",
       "| Colonne | Type | Taux de manquants |", "|---|---|---|"]
for c in config.BATCH_COLUMNS:
    md.append(f"| {c} | {raw[c].dtype} | {raw[c].isna().mean():.2%} |")
md += ["", "## 2. Nettoyage (règles de `src/config.py` → `RULES`)", "",
       "| Règle | Lignes retirées |", "|---|---|"]
md += [f"| {k} | {v:,} |".replace(",", " ") for k, v in counts.items()]

# --- Statistiques par type ---------------------------------------------------
stats = clean.groupby("type_local").agg(
    ventes=("id_mutation", "size"), prix_median=("valeur_fonciere", "median"),
    prix_m2_median=("prix_m2", "median"), surface_mediane=("surface_reelle_bati", "median"),
    pieces_mediane=("nombre_pieces_principales", "median"), terrain_median=("surface_terrain", "median"))
md += ["", "## 3. Maison vs Appartement (après nettoyage)", "",
       stats.round(0).astype(int).to_markdown() if hasattr(stats, "to_markdown") else stats.to_string()]

# --- Fig 1 : distribution du prix au m² --------------------------------------
fig, ax = plt.subplots(figsize=(8, 4))
pmax = clean["prix_m2"].quantile(0.995)
bins = np.arange(0, pmax + 150, max(50, round(pmax / 55, -1)))
for t, c in COLORS.items():
    v = clean.loc[clean["type_local"] == t, "prix_m2"]
    ax.hist(v, bins=bins, histtype="step", linewidth=2, color=c,
            label=f"{t} — médiane {fmt_eur(v.median())} €/m²")
ax.legend(frameon=False, loc="upper right")
ax.set_title("Distribution du prix au m²")
ax.set_xlabel("Prix au m² (€)")
ax.set_ylabel("Nombre de ventes")
ax.xaxis.set_major_formatter(fmt_eur)
md += ["", "## 4. Distributions", "", f"![prix m2]({save(fig, 'distribution_prix_m2.png')})"]

# --- Fig 2 : prix et surface par type (petits multiples) ---------------------
fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
for ax, col, lab, b in [(axes[0], "valeur_fonciere", "Prix de vente (k€)", np.linspace(0, clean["valeur_fonciere"].quantile(0.99) / 1000, 41)),
                         (axes[1], "surface_reelle_bati", "Surface habitable (m²)", np.arange(0, 260, 5))]:
    for t, c in COLORS.items():
        v = clean.loc[clean["type_local"] == t, col]
        ax.hist(v / (1000 if col == "valeur_fonciere" else 1), bins=b, histtype="step", linewidth=2, color=c, label=t)
    ax.set_xlabel(lab)
axes[0].set_title("Prix et surface")
axes[0].set_ylabel("Nombre de ventes")
axes[1].legend(frameon=False)
md += ["", f"![prix surface]({save(fig, 'distribution_prix_surface.png')})"]

# --- Fig 3 : évolution trimestrielle (deux graphiques, pas de double axe) -----
q = clean.assign(q=clean["date_mutation"].dt.to_period("Q").dt.to_timestamp())
g = q.groupby(["q", "type_local"]).agg(n=("id_mutation", "size"), pm2=("prix_m2", "median")).reset_index()
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
last = g[g["q"] == g["q"].max()].set_index("type_local")
for t, c in COLORS.items():
    d = g[g["type_local"] == t]
    axes[0].plot(d["q"], d["n"], color=c, linewidth=2)
    axes[1].plot(d["q"], d["pm2"], color=c, linewidth=2)
    for ax, col in [(axes[0], "n"), (axes[1], "pm2")]:
        y = d[col]
        # étiquettes de fin de courbe : celle du haut au-dessus, l'autre en dessous
        up = last[col].get(t, 0) >= last[col].drop(t).max()
        ax.annotate(t, (d["q"].iloc[-1], y.iloc[-1]), xytext=(4, 6 if up else -6),
                    textcoords="offset points", va="bottom" if up else "top", color=INK)
axes[0].set_title("Ventes par trimestre")
axes[1].set_title("Prix au m² médian par trimestre (€)")
axes[1].yaxis.set_major_formatter(fmt_eur)
for ax in axes:
    ax.margins(x=0.15)
tot = q.groupby("q").size()
def trim(ts):
    return f"{ts.year}-T{ts.quarter}"


lignes = [f"- Ventes par trimestre : max {fmt_eur(tot.max())} ({trim(tot.idxmax())}), "
          f"min {fmt_eur(tot.min())} ({trim(tot.idxmin())})."]
for t in COLORS:
    d = g[g["type_local"] == t].set_index("q")["pm2"]
    lignes.append(f"- {t} : prix/m² médian {fmt_eur(d.iloc[0])} € ({d.index[0].year}) → pic "
                  f"{fmt_eur(d.max())} € ({d.idxmax().year}) → {fmt_eur(d.iloc[-1])} € ({d.index[-1].year}).")
md += ["", "## 5. Évolution temporelle", "", *lignes, "",
       "Les prix évoluent sur la période : un prix de début de période n'est pas comparable "
       "à un prix récent, d'où l'actualisation par un indice trimestriel avant l'entraînement.", "",
       f"![evolution]({save(fig, 'evolution_trimestrielle.png')})"]

# --- Fig 4 : carte du prix au m² médian par commune ---------------------------
com = clean.groupby("code_commune").agg(lat=("latitude", "median"), lon=("longitude", "median"),
                                        pm2=("prix_m2", "median"), n=("id_mutation", "size"))
com = com[com["n"] >= 10]
fig, ax = plt.subplots(figsize=(7, 6.5))
sc = ax.scatter(com["lon"], com["lat"], c=com["pm2"], s=np.sqrt(com["n"]) * 4, cmap="Blues",
                vmin=com["pm2"].quantile(0.05), vmax=com["pm2"].quantile(0.95), edgecolors="white", linewidths=0.6)
cb = fig.colorbar(sc, ax=ax, shrink=0.7)
cb.set_label("Prix au m² médian (€)")
cb.outline.set_visible(False)
noms = clean.groupby("code_commune")["nom_commune"].first()
placed = []
for code, r in com.sort_values("n", ascending=False).iterrows():
    if len(placed) >= 7 or any(abs(r["lon"] - x) < 0.25 and abs(r["lat"] - y) < 0.06 for x, y in placed):
        continue
    placed.append((r["lon"], r["lat"]))
    ax.annotate(noms[code], (r["lon"], r["lat"]), xytext=(5, 3), textcoords="offset points", fontsize=8, color=INK)
ax.set_title("Prix au m² médian par commune (taille = nb de ventes)")
ax.set_xlabel("Longitude")
ax.set_ylabel("Latitude")
ax.set_aspect(1 / np.cos(np.radians(com["lat"].median())))
md += ["", "## 6. Géographie", "",
       f"Le prix au m² médian varie de {fmt_eur(com['pm2'].quantile(0.05))} € à "
       f"{fmt_eur(com['pm2'].quantile(0.95))} € d'une commune à l'autre (5e-95e centile, "
       "communes avec au moins 10 ventes). La localisation pèse donc fortement sur le prix, "
       "d'où la feature « prix au m² de référence par commune ».", "",
       f"![carte]({save(fig, 'carte_prix_m2_communes.png')})"]

top_com = com.join(noms).sort_values("pm2", ascending=False)
md += ["", "Communes les plus chères (≥ 10 ventes) :", "", "| Commune | Prix/m² médian | Ventes |", "|---|---|---|"]
md += [f"| {r.nom_commune} | {fmt_eur(r.pm2)} € | {r.n} |" for r in top_com.head(10).itertuples()]
md += ["", "Communes les moins chères :", "", "| Commune | Prix/m² médian | Ventes |", "|---|---|---|"]
md += [f"| {r.nom_commune} | {fmt_eur(r.pm2)} € | {r.n} |" for r in top_com.tail(10).itertuples()]

(config.REPORTS_DIR / "eda.md").write_text("\n".join(md) + "\n")
print("EDA -> reports/eda.md + reports/figures/")
