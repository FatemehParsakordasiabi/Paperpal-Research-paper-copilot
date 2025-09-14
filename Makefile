
install:
	pip install -r requirements.txt

format:
	pre-commit run -a || true

ingest:
	python -m rag.ingest --input_dir $(INPUT_DIR) --index_dir $(INDEX_DIR)

app:
	streamlit run app/streamlit_app.py

api:
	uvicorn api.main:app --reload --port 8000

test:
	pytest -q

eval:
	python -m eval.ragas_eval --index_dir $(INDEX_DIR)
