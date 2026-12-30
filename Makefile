# Run from the project root with the virtual environment active.
.PHONY: setup install lint test data backtest report holdout readme forecast app docker-build docker-run all

install:
	python -m pip install -r requirements.txt -r requirements-dl.txt

# Creates .env from the example (never overwrites) and installs everything.
setup: install
	python -c "import pathlib, shutil; pathlib.Path('.env').exists() or shutil.copy('.env.example', '.env')"

lint:
	ruff check src tests

test:
	pytest -q

data:
	python -m src.extract
	python -m src.data
	python -m src.eda

backtest:
	python -m src.stat_models
	python -m src.gbm_models
	python -m src.seq_model
	python -m src.intervals

report:
	python -m src.report

holdout:
	python -m src.final --reproduce

readme:
	python -m src.readme

forecast:
	python -m src.forecast --horizon 28

app:
	python -m streamlit run src/app.py

docker-build:
	docker build -t demand-forecasting .

docker-run:
	docker run --rm -p 8501:8501 -v "$(CURDIR)/data:/app/data" -v "$(CURDIR)/outputs:/app/outputs" demand-forecasting

# Everything that produces the numbers in the documents (needs the database).
all: data backtest report holdout readme forecast