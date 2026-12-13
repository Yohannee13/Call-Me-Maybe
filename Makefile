.PHONY: install run debug clean lint lint-strict

export UV_CACHE_DIR = $(HOME)/goinfre/.cache/uv
export HF_HOME = $(HOME)/goinfre/.cache/huggingface

MYPY_FLAGS = --warn-return-any --warn-unused-ignores --ignore-missing-imports \
	--disallow-untyped-defs --check-untyped-defs

install:
	uv sync

run: install
	uv run python -m src $(ARGS)

debug: install
	uv run python -m pdb -m src $(ARGS)

clean:
	find . -path ./.venv -prune -o -type d \( -name __pycache__ -o -name .mypy_cache \
		-o -name .pytest_cache \) -exec rm -rf {} +

lint:
	uv run flake8 .
	uv run mypy . $(MYPY_FLAGS)

lint-strict:
	uv run flake8 .
	uv run mypy . --strict
