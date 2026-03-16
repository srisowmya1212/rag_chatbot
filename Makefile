.PHONY: help setup install-backend install-frontend run-backend run-frontend \
        docker-up docker-down docker-logs ingest test lint clean

# Default target
help:
	@echo ""
	@echo "╔══════════════════════════════════════════════════════╗"
	@echo "║            RAG Chatbot — Developer Commands          ║"
	@echo "╚══════════════════════════════════════════════════════╝"
	@echo ""
	@echo "  Setup:"
	@echo "    make setup            Copy .env.example to .env"
	@echo "    make install-backend  Install backend dependencies"
	@echo "    make install-frontend Install frontend dependencies"
	@echo ""
	@echo "  Run locally:"
	@echo "    make run-backend      Start FastAPI on :8000"
	@echo "    make run-frontend     Start Streamlit on :8501"
	@echo ""
	@echo "  Docker:"
	@echo "    make docker-up        Build & start all containers"
	@echo "    make docker-down      Stop all containers"
	@echo "    make docker-logs      Tail container logs"
	@echo ""
	@echo "  Data:"
	@echo "    make ingest           Re-index all PDFs in data/documents/"
	@echo ""
	@echo "  Dev:"
	@echo "    make test             Run backend test suite"
	@echo "    make lint             Run ruff linter"
	@echo "    make clean            Remove cache and build artifacts"
	@echo ""

setup:
	@cp -n .env.example .env 2>/dev/null || echo ".env already exists — skipping"
	@echo "✓ .env created. Edit it and add your DEEPSEEK_API_KEY."

install-backend:
	pip install -r backend/requirements.txt

install-frontend:
	pip install -r frontend/requirements.txt

run-backend:
	cd backend && uvicorn app.main:app --reload --host 0.0.0.0 --port 8000

run-frontend:
	cd frontend && streamlit run app/main.py --server.port 8501 --server.address 0.0.0.0

docker-up:
	docker compose up --build -d
	@echo ""
	@echo "✓ Services started:"
	@echo "  Backend  → http://localhost:8000/api/docs"
	@echo "  Frontend → http://localhost:8501"

docker-down:
	docker compose down

docker-logs:
	docker compose logs -f

ingest:
	cd backend && python scripts/ingest.py

test:
	cd backend && pytest tests/ -v --tb=short

lint:
	cd backend && ruff check app/ --fix

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name ".ruff_cache" -exec rm -rf {} + 2>/dev/null || true
	@echo "✓ Cache cleared"
