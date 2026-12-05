IMAGE_NAME := bondengine

.PHONY: run local-run test benchmark docker-build docker-run

run: docker-build docker-run

docker-build:
	docker build --no-cache -t $(IMAGE_NAME) .

docker-run:
	docker run --rm -p 8000:8000 $(IMAGE_NAME)

local-run:
	uv sync --frozen
	uv run python -m bondengine.benchmark
	uv run uvicorn bondengine.api:app --host 0.0.0.0 --port 8000

test:
	uv sync --frozen --extra dev
	uv run pytest -v

benchmark:
	uv sync --frozen
	uv run python -m bondengine.benchmark
