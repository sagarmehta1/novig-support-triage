.PHONY: install test eval dev

install:
	pip install -r requirements.txt

test:
	pytest -q

eval:
	python -m src.cli --split eval

dev:
	python -m src.cli --split train --holdout 6
