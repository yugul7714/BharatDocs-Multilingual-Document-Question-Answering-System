setup:
	python3 -m venv .venv && . .venv/bin/activate && pip install -U pip && pip install -r requirements.txt

run-api:
	. .venv/bin/activate && python -m uvicorn backend.app:app --reload --port 8000

run-ui:
	. .venv/bin/activate && streamlit run frontend/app.py