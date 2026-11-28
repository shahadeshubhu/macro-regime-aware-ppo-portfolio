.PHONY: install test lint data walk-forward dissertation all

install:
	pip install -e ".[dev]"

test:
	pytest -q

lint:
	ruff check src tests

data:
	regime-ppo data --config configs/walk_forward.yaml

walk-forward:
	regime-ppo run --config configs/walk_forward.yaml --update-readme README.md

dissertation:
	regime-ppo run --config configs/dissertation_in_sample.yaml --update-readme README.md

all: walk-forward dissertation
