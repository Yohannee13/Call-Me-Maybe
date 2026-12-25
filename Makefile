.PHONY: install run debug clean lint lint-strict check-vocab try-names \
        try-values test validate evaluate

export UV_CACHE_DIR = $(HOME)/goinfre/.cache/uv
export HF_HOME = $(HOME)/goinfre/.cache/huggingface

MYPY_FLAGS = --warn-return-any --warn-unused-ignores --ignore-missing-imports \
	--disallow-untyped-defs --check-untyped-defs

install:
	uv sync

run:
	uv run python -m src $(ARGS)

debug:
	uv run python -m pdb -m src $(ARGS)

clean:
	find . -path ./.venv -prune -o -type d \( -name __pycache__ -o -name .mypy_cache \
		-o -name .pytest_cache \) -exec rm -rf {} +

lint:
	uv run flake8 . --extend-exclude=.venv,llm_sdk
	uv run mypy . $(MYPY_FLAGS)

lint-strict:
	uv run flake8 . --extend-exclude=.venv,llm_sdk
	uv run mypy . --strict

check-vocab:
	uv run python -m tools.check_vocabulary

check-names:
	uv run python -m tools.try_names

check-values:
	uv run python -m tools.try_values

test:
	uv run pytest

evaluate:
	uv run python -m tools.evaluate $(STYLES)

validate:
	uv run python -m tools.validate_output $(ARGS)
