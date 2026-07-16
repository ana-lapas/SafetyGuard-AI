# Makefile - Comandos para desenvolvimento e produção
.PHONY: help install dev test lint format run clean docker-build docker-run docs

# Variáveis
PYTHON := python3
VENV := venv
PYTEST := $(VENV)/bin/pytest
STREAMLIT := $(VENV)/bin/streamlit

help:
	@echo "🛡️  SafetyGuard AI - Comandos"
	@echo ""
	@echo "Desenvolvimento:"
	@echo "  make install      - Instala dependências"
	@echo "  make dev          - Instala dependências de desenvolvimento"
	@echo "  make test         - Executa testes"
	@echo "  make lint         - Verifica estilo do código"
	@echo "  make format       - Formata código"
	@echo "  make clean        - Limpa arquivos temporários"
	@echo ""
	@echo "Execução:"
	@echo "  make run          - Processa vídeo (modo seguro)"
	@echo "  make batch        - Processa em batches"
	@echo "  make dashboard    - Roda dashboard"
	@echo "  make info         - Exibe informações do sistema"
	@echo ""
	@echo "Docker:"
	@echo "  make docker-build - Constrói imagem"
	@echo "  make docker-run   - Roda container"
	@echo "  make docker-stop  - Para container"
	@echo "  make docker-logs  - Ver logs"

install:
	@echo "📦 Instalando dependências..."
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -r requirements.txt

dev:
	@echo "🔧 Instalando dependências de desenvolvimento..."
	make install
	$(PYTHON) -m pip install -r requirements-dev.txt

test:
	@echo "🧪 Executando testes..."
	$(PYTEST) tests/ -v --cov=src --cov-report=html

lint:
	@echo "🔍 Verificando estilo do código..."
	$(PYTHON) -m black --check src/ dashboard/
	$(PYTHON) -m flake8 src/ dashboard/
	$(PYTHON) -m mypy src/

format:
	@echo "🎨 Formatando código..."
	$(PYTHON) -m black src/ dashboard/
	$(PYTHON) -m isort src/ dashboard/

run:
	@echo "🎬 Processando vídeo (modo seguro)..."
	$(PYTHON) -m src.main --mode process --skip 70 --conf 0.3

batch:
	@echo "📦 Processando em batches..."
	$(PYTHON) -m src.main --mode batch --batch 5000 --skip 70 --conf 0.3

dashboard:
	@echo "📊 Iniciando dashboard..."
	$(STREAMLIT) run dashboard/app.py

info:
	@echo "ℹ️  Informações do sistema..."
	$(PYTHON) -m src.main --mode info

clean:
	@echo "🧹 Limpando arquivos..."
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	find . -type f -name "*.so" -delete
	rm -rf .pytest_cache/ .mypy_cache/ .coverage htmlcov/
	rm -rf data/checkpoints/ data/*.tmp

docker-build:
	@echo "🐳 Construindo imagem Docker..."
	docker-compose -f docker/docker-compose.yml build

docker-run:
	@echo "🐳 Iniciando container..."
	docker-compose -f docker/docker-compose.yml up -d

docker-stop:
	@echo "🐳 Parando container..."
	docker-compose -f docker/docker-compose.yml down

docker-logs:
	@echo "🐳 Visualizando logs..."
	docker-compose -f docker/docker-compose.yml logs -f

# Aliases
.PHONY: run-full
run-full: batch

.PHONY: run-safe
run-safe: run

.PHONY: all
all: install test run