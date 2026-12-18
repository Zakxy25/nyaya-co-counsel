.PHONY: install lint typecheck test eval-lite eval-retrieval corpus crosswalk index ci ui clean

install:
	uv sync --extra dev || pip install -e ".[dev]"

lint:
	ruff check src tests eval
	ruff format --check src tests eval

typecheck:
	mypy

test:
	pytest --cov=nyaya --cov-report=term-missing

eval-lite:
	PYTHONPATH=src:. python -m eval.run_lite --cases data/golden/examples

eval-retrieval:
	PYTHONPATH=src:. python -m eval.run_retrieval --retriever bm25 | tail -1
	PYTHONPATH=src:. python -m eval.run_retrieval --retriever hybrid | tail -1

corpus:
	python -m nyaya.ingestion.indiacode
	python -m nyaya.ingestion.sc_judgments build

crosswalk:
	python -m nyaya.ingestion.crosswalk_tables

index:
	python -m nyaya.retrieval.hybrid data/corpus/acts.jsonl data/corpus/sc_judgments.jsonl

ci: lint typecheck test eval-lite

ui:
	streamlit run ui/app.py

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage dist build
