import numpy as np
import pandas as pd
import pytest

from bands import backtest as bt
from bands import metrics as mt
from bands.experiments import Setup, grid, holdout, load_design, neighbourhood_choice, train
from bands.signals import check_days, choppiness_score, relative_log_index, signals_at, variance_ratio


def synthetic(n=6000, seed=0, start="1990-01-01"):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=n)
    risky = rng.normal(0.0003, 0.011, n)
    safe = rng.normal(0.0001, 0.0005, n)
    rf = np.full(n, 0.0001)
    return pd.DataFrame({"risky": risky, "safe": safe, "rf": rf}, index=dates)


@pytest.fixture
def cfg_data(tmp_path):
    cfg = load_design()
    df = synthetic()
    df.to_csv(tmp_path / "us_6040.csv")
    cfg["tests"]["A"]["train_end"] = "2002-12-31"
    cfg["robustness"]["bootstrap"]["reps"] = 50
    return cfg, tmp_path


def test_no_trade_inside_band():
    df = synthetic(800)
    m = bt.Market.from_frame(df, 0.001, 0.001, [])
    sig = pd.DataFrame({"T": 0.0, "M": 0.0, "T12": 0.0}, index=np.flatnonzero(check_days(m.dates)))
    dec = bt.band_decider(m, sig, [0.6], [0.5], [0], [0], [0], clip=(0.01, 0.5))
    r = bt.run(m, 0, 800, dec, 1, np.array([0.6]))
    assert np.all(r.trade == 0) and np.all(r.cost == 0)


def test_trade_to_edge_and_tax_only_on_buys():
    df = synthetic(300)
    m = bt.Market.from_frame(df, 0.0, 0.0, [["1980-01-01", 0.005]])
    idx = np.flatnonzero(check_days(m.dates))
    sig = pd.DataFrame({"T": 0.0, "M": 0.0, "T12": 0.0}, index=idx)
    dec = bt.band_decider(m, sig, [0.6], [0.05], [0], [0], [0])
    i = idx[0]
    assert np.isclose(dec(i, np.array([0.70]))[0], 0.65)
    assert np.isclose(dec(i, np.array([0.50]))[0], 0.55)
    # forced sells pay no tax, forced buys do
    sell = bt.run(m, i, i + 1, lambda j, w: np.array([0.5]), 1, np.array([0.9]))
    buy = bt.run(m, i, i + 1, lambda j, w: np.array([0.9]), 1, np.array([0.5]))
    assert sell.tax[0, 0] == 0 and buy.tax[0, 0] > 0


def test_signals_use_no_future_data():
    df = synthetic(2000)
    L = relative_log_index(df.risky.values, df.safe.values)
    i = 1500
    L2 = L.copy(); L2[i:] += np.cumsum(np.random.default_rng(1).normal(0, 1, len(L) - i))
    assert choppiness_score(L, i) == choppiness_score(L2, i)


def test_variance_ratio_random_walk_near_one():
    x = np.random.default_rng(3).normal(size=20000)
    assert abs(variance_ratio(x, 4) - 1) < 0.05


def test_decomposition_adds_up(cfg_data):
    cfg, d = cfg_data
    S = Setup(cfg, "A", d)
    G = grid(cfg).iloc[[0, 50, 100]]
    r = S.run_band(G, "holdout")
    b = S.bench("holdout")
    dec = mt.decompose(r, b, S.m.risky, S.m.safe, S.split)
    assert np.allclose(dec[["level", "timing", "costs", "taxes"]].sum(axis=1), dec.arith_total)
    assert np.allclose(dec.arith_total + dec.compounding, dec.cagr_gap)


def test_neighbourhood_choice_prefers_plateau():
    v = np.zeros(25); v[0] = 10.0          # a lone spike
    v.reshape(5, 5)[2:5, 2:5] = 3.0        # a broad plateau
    k = neighbourhood_choice(v, (5, 5))
    assert np.unravel_index(k, (5, 5)) == (3, 3)


def test_train_then_holdout_runs(cfg_data):
    cfg, d = cfg_data
    ch = train(cfg, "A", d)
    assert ch["chosen_index"] < 144
    res = holdout(cfg, "A", d, ch)
    assert set(["state_band", "strategic_rebalancing", "fixed_band", "monthly"]) <= set(res["table"].index)
    assert res["heat_a"].shape == (4, 4)
