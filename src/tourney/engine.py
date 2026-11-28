"""Generic daily engine. Target weights decided at the close of day t (from data
up to t-1) are traded at that close and earn day t+1's returns. Rows of the
target frame that are all NaN mean: no trade, let weights drift. Whatever is not
invested (1 - sum of weights, which may exceed 1 with shorts) earns cash."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

DAYS = 252


def simulate(R: pd.DataFrame, rf: pd.Series, decide, cost: float) -> pd.DataFrame:
    """`decide(t, w)` returns the post-trade weights at the close of day t (an
    array over R's columns), or None for no trade. It must only use data up to t-1."""
    R = R.fillna(0.0)
    Rv, rfv = R.to_numpy(float), rf.reindex(R.index).fillna(0.0).to_numpy(float)
    n, k = Rv.shape
    w = np.zeros(k)
    out = np.zeros((n, 3))           # net return, turnover, gross exposure
    for t in range(n):
        gross = w @ Rv[t] + (1.0 - w.sum()) * rfv[t]
        denom = 1.0 + gross
        w = w * (1.0 + Rv[t]) / denom if denom > 0 else w
        turn = 0.0
        new = decide(t, w)
        if new is not None:
            new = np.nan_to_num(np.asarray(new, float))
            turn = np.abs(new - w).sum()
            w = new
        out[t] = (gross - turn * cost * (1 + gross), turn, np.abs(w).sum())
    return pd.DataFrame(out, index=R.index, columns=["r", "turnover", "exposure"])


def month_ends(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    s = pd.Series(idx, index=idx)
    return pd.DatetimeIndex(s.groupby(idx.to_period("M")).max().values)


def stats_of(res: pd.DataFrame, rf: pd.Series) -> dict:
    r = res["r"]
    ex = r - rf.reindex(r.index).fillna(0.0)
    years = len(r) / DAYS
    wealth = (1 + r).cumprod()
    dd = (wealth / wealth.cummax() - 1).min()
    sr = ex.mean() / ex.std(ddof=1) * np.sqrt(DAYS) if ex.std() > 0 else np.nan
    return {"cagr": wealth.iloc[-1] ** (1 / years) - 1, "vol": r.std(ddof=1) * np.sqrt(DAYS),
            "sharpe": sr, "max_dd": dd, "turnover_pa": res["turnover"].sum() / years,
            "avg_exposure": res["exposure"].mean(), "years": years,
            "skew": stats.skew(ex), "kurt": stats.kurtosis(ex, fisher=False)}


def deflated_sharpe(sr_ann: float, T_days: int, skew: float, kurt: float, all_sr_ann: np.ndarray) -> float:
    """Bailey & Lopez de Prado (2014), on daily returns."""
    sr = sr_ann / np.sqrt(DAYS)
    srs = np.asarray(all_sr_ann, float) / np.sqrt(DAYS)
    srs = srs[np.isfinite(srs)]
    N = len(srs)
    g = 0.5772156649
    sr0 = np.sqrt(np.var(srs, ddof=1)) * ((1 - g) * stats.norm.ppf(1 - 1 / N) + g * stats.norm.ppf(1 - 1 / (N * np.e)))
    z = (sr - sr0) * np.sqrt(T_days - 1) / np.sqrt(max(1e-12, 1 - skew * sr + (kurt - 1) / 4 * sr ** 2))
    return float(stats.norm.cdf(z))
