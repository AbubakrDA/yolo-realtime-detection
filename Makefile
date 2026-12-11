.PHONY: install install-dev run test lint format benchmark docker iot-up

install:
	python -m pip install -e .

install-dev:
	python -m pip install -e ".[dev]"

run:
	streamlit run app/Home.py

test:
	pytest

lint:
	ruff check .
	mypy src/yolo_rt scripts

format:
	ruff check --fix .
	ruff format .
	black .

benchmark:
	python scripts/run_benchmark.py --source data/samples --models yolo26n.pt --formats pytorch

docker:
	docker compose up --build

iot-up:
	python scripts/iot_up.py
