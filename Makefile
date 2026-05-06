"""
Makefile for common development tasks
"""

.PHONY: help install dev test train serve clean lint format

help:
	@echo "WiFiDensePose Development Commands"
	@echo "===================================="
	@echo "make install     - Install dependencies"
	@echo "make dev         - Install dev dependencies"
	@echo "make test        - Run tests"
	@echo "make lint        - Run linting"
	@echo "make format      - Format code with black"
	@echo "make train       - Train model"
	@echo "make api         - Start API server"
	@echo "make frontend    - Start frontend dev server"
	@echo "make docker      - Build and run with Docker"
	@echo "make clean       - Clean up artifacts"

install:
	pip install -r requirements.txt

dev:
	pip install -r requirements.txt
	pip install pytest pytest-cov pytest-asyncio black flake8 mypy jupyter

test:
	pytest tests/ -v --cov=ml --cov=app

lint:
	flake8 ml/ app/ tools/ --max-line-length=100
	mypy ml/ app/ --ignore-missing-imports

format:
	black ml/ app/ tools/ tests/

train:
	python -m ml.scripts.train --config ml/configs/base.yaml --help

api:
	uvicorn app.api.main:app --host 0.0.0.0 --port 8000 --reload

frontend:
	cd frontend && npm install && npm run dev

collect-data:
	python tools/csi_data_collector.py --port COM3 --label walking

clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type d -name .pytest_cache -exec rm -rf {} +
	find . -type d -name .mypy_cache -exec rm -rf {} +
	rm -rf build/ dist/ *.egg-info
	cd frontend && rm -rf node_modules dist

docker-build:
	docker-compose build

docker-up:
	docker-compose up -d

docker-down:
	docker-compose down

.DEFAULT_GOAL := help
