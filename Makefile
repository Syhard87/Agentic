PY ?= python

.PHONY: install data streets pipeline force eda batch app test demo

install:            ## Installe les dépendances
	$(PY) -m pip install -r requirements.txt

data:               ## Télécharge DVF 77 et dépose le lot v1 dans data/incoming/
	$(PY) scripts/build_base.py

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
