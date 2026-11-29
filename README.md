# Pre-registered strategy tests

Code, data scripts, pre-registrations and results for two frozen studies by Sihlangu Mthembu (2026).

## 1. Six remixed anomalies, one frozen test (main paper)

Published: [doi.org/10.5281/zenodo.24629010](https://doi.org/10.5281/zenodo.24629010) (Zenodo). Also submitted to SSRN.

`paper_tournament/main.pdf`: a tournament of six strategies, each a published anomaly with one new twist.
Every candidate and all 58 variants were committed before any data was downloaded. Variants and a shortlist
were chosen on training years only. The holdout years were run once, after the finalist was chosen.

| Step | File or tag |
| --- | --- |
| Pre-registration | `configs/tournament.yaml` (commit `d7cb040`) |
| Training leaderboard, chosen variants | `results/tourney/leaderboard.csv`, tag `tournament-frozen` |
| Finalist, chosen on training results | `configs/tournament_choice.json` |
| Holdout, every candidate | `results/tourney/holdout.csv` |

Result: the finalist (turn of the month in uptrends) failed out of sample. The other shortlisted
strategy, volatility-managed momentum with a bear-market switch, survived 2000–2026: Sharpe ratio 0.56
against 0.21 for plain momentum, with a maximum drawdown of 24.9% against 63.3%.

Rerun: the GitHub Actions workflows `tournament` (stage `train`, then `holdout`) and `tournament-analysis`,
then `PYTHONPATH=src python -m tourney.report` and `latexmk -pdf` in `paper_tournament/`.

## 2. State-dependent rebalancing bands (companion study)

`paper/main.pdf`: no-trade bands that move with trend and choppiness, tested against Strategic
Rebalancing in nine portfolios, including three markets that tax share purchases. Frozen with tag
`design-frozen`. Result: no out-of-sample gain over a fixed band.

Rerun: workflow `paper`, or `make reproduce` locally.

## QuantConnect

- `qc/momentum_tilt.py`: a long-only, ETF translation of the surviving momentum idea, for illustration.
  It was not part of the tested evidence.
  Public backtest, June 2014 to August 2026: <https://www.quantconnect.cloud/backtest/cf38691cb8fd81565ecdc42ebb6ea2b9/>
  (15.7% a year, Sharpe 0.62, maximum drawdown 33.9%, beta 1.03, after fees).
- `qc/main.py`: the rebalancing band on SPY and BIL.

## Data

All data is free and is downloaded by `data/fetch.py` from Kenneth French's data library, Yahoo Finance,
DBnomics and the ECB. No market data is stored in this repository.

## AI use

Claude (Anthropic) helped write the code and edit the text. The designs, choices and conclusions are the
author's.

MIT licence.
