.PHONY: setup backend backend-dev frontend test check models
PYTHON ?= python3.10
setup:
	$(PYTHON) -m venv backend/.venv
	backend/.venv/bin/python -m pip install -e './backend[dev]'
	cd frontend && npm ci
# Models load once per process; this server keeps them loaded until you stop it.
backend:
	backend/.venv/bin/uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000 --ws-max-size 1000000
# Auto-restarts (and reloads the models) only when backend application code changes.
backend-dev:
	backend/.venv/bin/uvicorn app.main:app --app-dir backend --reload --reload-dir backend/app --host 127.0.0.1 --port 8000 --ws-max-size 1000000
frontend:
	cd frontend && npm run dev
test:
	backend/.venv/bin/python -m pytest backend/tests
	cd frontend && npm run test
check:
	backend/.venv/bin/ruff check backend
	backend/.venv/bin/ruff format --check backend
	cd frontend && npm run build
models:
	backend/.venv/bin/python backend/scripts/verify_models.py
