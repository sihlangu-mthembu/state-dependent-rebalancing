.PHONY: install test data train holdout report reproduce paper
install:
	pip install -e ".[fetch,test]"
test:
	pytest -q
data:
	python data/fetch.py
train:
	python -m bands train --out results/train
holdout:
	python -m bands holdout --out results/holdout
report:
	python -m bands report --out results
# rebuilds every table and figure from the frozen parameter choice
reproduce: install data holdout report
paper:
	cd paper && latexmk -pdf -interaction=nonstopmode main.tex
