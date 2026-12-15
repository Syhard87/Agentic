"""Génère un nouveau lot de données synthétiques (même schéma que les lots propres)
pour démontrer le pipeline automatique (Phase B).

Méthode : on rééchantillonne les ventes réelles des 12 derniers mois, on les
date APRÈS le dernier lot (nouvelles transactions), on bruite légèrement les
surfaces et on applique une hausse de prix (`--drift`, +4 % par défaut) plus un
bruit log-normal. Quelques lignes volontairement invalides (`--bad-rate`)
permettent de voir les contrôles qualité les mettre en quarantaine.

    python scripts/generate_batch.py --name v2 --n 4000
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402
from src.ingest import load_batches  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--name", default="v2")
p.add_argument("--n", type=int, default=4000)
p.add_argument("--drift", type=float, default=0.04, help="hausse de prix appliquée")
p.add_argument("--months", type=int, default=6, help="période couverte après le dernier lot")
p.add_argument("--bad-rate", type=float, default=0.01, help="part de lignes invalides injectées")
p.add_argument("--seed", type=int, default=0)
a = p.parse_args()

rng = np.random.default_rng(a.seed)
base = load_batches()
if base.empty:
    sys.exit("Aucun lot existant : construisez d'abord v1 (make data && make pipeline).")
last = base["date_mutation"].max()
recent = base[base["date_mutation"] > last - pd.DateOffset(months=12)]
s = recent.sample(a.n, replace=True, random_state=a.seed).reset_index(drop=True)

# Nouvelles dates : après la dernière vente connue
days = rng.integers(1, a.months * 30, len(s))
s["date_mutation"] = (last + pd.to_timedelta(days, unit="D")).strftime("%Y-%m-%d")
s["id_mutation"] = [f"SYN-{a.name}-{i:06d}" for i in range(len(s))]

# Bruit sur la surface (prix ajusté proportionnellement), hausse + bruit sur le prix
k = rng.normal(1, 0.05, len(s)).clip(0.85, 1.15)
s["surface_reelle_bati"] = (s["surface_reelle_bati"] * k).round()
noise = rng.lognormal(0, 0.06, len(s))
s["valeur_fonciere"] = (s["valeur_fonciere"] * k * (1 + a.drift) * noise).round(-2)
s["longitude"] = s["longitude"] + rng.normal(0, 0.002, len(s))
s["latitude"] = s["latitude"] + rng.normal(0, 0.002, len(s))

# Lignes invalides (pour la démonstration des contrôles qualité)
n_bad = int(len(s) * a.bad_rate)
if n_bad:
    idx = rng.choice(len(s), n_bad, replace=False)
    third = np.array_split(idx, 3)
    s.loc[third[0], "surface_reelle_bati"] = np.nan
    s.loc[third[1], "valeur_fonciere"] = -1
    s.loc[third[2], "code_commune"] = "75056"

s = s[config.BATCH_COLUMNS]
out = config.INCOMING_DIR / f"{a.name}_synthetique.csv"
config.INCOMING_DIR.mkdir(parents=True, exist_ok=True)
s.to_csv(out, index=False)
print(f"Lot {a.name} : {len(s)} lignes ({n_bad} invalides) du "
      f"{s['date_mutation'].min()} au {s['date_mutation'].max()} -> {out.relative_to(config.ROOT)}")
