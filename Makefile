PY ?= python

.PHONY: install data data-2026 dpe streets pipeline force eda batch app test demo

install:            ## Installe les dépendances
	$(PY) -m pip install -r requirements.txt

data:               ## Télécharge DVF (07/2021-12/2025) et dépose le lot v1 dans data/incoming/
	$(PY) scripts/build_base.py

data-2026:          ## Dépose le lot v2 : DVF 1er semestre 2026 (après scripts/extract_dvf_national.py)
	$(PY) scripts/build_base.py --periode 2026s1

dpe:                ## Télécharge les DPE ADEME des appartements et les relie aux ventes
	$(PY) scripts/fetch_dpe.py
	$(PY) scripts/match_dpe.py

iteration2:         ## Entraîne le modèle itération 2 (appartements, LightGBM + DPE) servi par l'app
	$(PY) scripts/train_iteration2.py

streets:            ## Construit le référentiel des rues (code postal + position) pour l'app
	$(PY) scripts/build_streets.py

pipeline:           ## Lance le pipeline (seulement s'il y a de nouveaux lots)
	$(PY) -m src.pipeline run --trigger make

force:              ## Réentraîne même sans nouveau lot
	$(PY) -m src.pipeline run --force --trigger make

eda:                ## Génère reports/eda.md et les figures
	$(PY) scripts/eda.py

batch:              ## Génère un lot synthétique : make batch NAME=v2
	$(PY) scripts/generate_batch.py --name $(or $(NAME),v2)

app:                ## Lance l'app Flask sur http://localhost:5000
	$(PY) app/app.py

test:
	$(PY) -m pytest -q
