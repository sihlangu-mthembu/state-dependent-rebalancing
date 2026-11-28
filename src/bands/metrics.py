"""Performance measures, the four-part return breakdown and the statistics."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

DAYS = 252


def monthly(r: np.ndarray, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Compound daily returns (days x versions) into calendar months."""
    df = pd.DataFrame(np.log1p(r), index=dates)
    return np.expm1(df.groupby(dates.to_period("M")).sum())


def max_drawdown(r: np.ndarray) -> np.ndarray:
    wealth = np.cumprod(1.0 + r, axis=0)
    peak = np.maximum.accumulate(wealth, axis=0)
    return (wealth / peak - 1.0).min(axis=0)


def summary(run, rf: np.ndarray, target: float) -> pd.DataFrame:
    """One row per version."""
    r = run.r
    years = len(r) / DAYS
    cagr = np.prod(1.0 + r, axis=0) ** (1.0 / years) - 1.0
    mo = monthly(r, run.dates)
    rf_m = monthly(rf[:, None], run.dates).iloc[:, 0]
    ex = mo.sub(rf_m, axis=0)
    vol = mo.std(ddof=1) * np.sqrt(12)
    sharpe = ex.mean() / ex.std(ddof=1) * np.sqrt(12)
    month_end = run.dates.to_period("M")
    last = pd.Series(np.arange(len(run.dates))).groupby(month_end).max().to_numpy()
    gap = np.abs(run.w[last] - target)
    return pd.DataFrame({
        "cagr": cagr,
        "vol": vol.to_numpy(),
        "sharpe": sharpe.to_numpy(),
        "max_dd": max_drawdown(r),
        "turnover": np.abs(run.trade).sum(axis=0) / years,
        "cost_pa": run.cost.sum(axis=0) / years,
        "tax_pa": run.tax.sum(axis=0) / years,
        "avg_weight": run.w.mean(axis=0),
        "avg_gap": gap.mean(axis=0),
        "share_off10": (gap > 0.10).mean(axis=0),
        "trades_pa": (np.abs(run.trade) > 1e-12).sum(axis=0) / years,
    }, index=run.labels)


def decompose(run, bench, risky: np.ndarray, safe: np.ndarray, start: int) -> pd.DataFrame:
    """Annualised mean return over a cost-free benchmark, split exactly into
    level + timing - costs - taxes, plus the bridge to compound returns."""
    n = len(run.r)
    x = (risky[start:start + n] - safe[start:start + n])[:, None]
    dw = run.w - bench.w[:, [0]]
    level = dw.mean(axis=0) * x.mean() * DAYS
    timing = ((dw - dw.mean(axis=0)) * (x - x.mean())).mean(axis=0) * DAYS
    costs = run.cost.mean(axis=0) * DAYS
    taxes = run.tax.mean(axis=0) * DAYS
    arith = (run.r - bench.r[:, [0]]).mean(axis=0) * DAYS
    years = n / DAYS
    cagr = np.prod(1 + run.r, axis=0) ** (1 / years) - 1
    cagr_b = np.prod(1 + bench.r[:, 0]) ** (1 / years) - 1
    out = pd.DataFrame({"level": level, "timing": timing, "costs": -costs, "taxes": -taxes,
                        "arith_total": arith, "compounding": (cagr - cagr_b) - arith,
                        "cagr_gap": cagr - cagr_b}, index=run.labels)
    assert np.allclose(out.level + out.timing + out.costs + out.taxes, out.arith_total, atol=1e-10)
    return out


# ---- statistics ------------------------------------------------------------

def sharpe_diff_test(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """HAC test of equal Sharpe ratios on monthly excess returns, the delta
    method of Ledoit & Wolf (2008) with a Newey-West long-run covariance.
    Returns (annualised difference, two-sided p-value)."""
    T = len(a)
    y = np.column_stack([a, b, a ** 2, b ** 2])
    mu = y.mean(axis=0)
    ma, mb, ga, gb = mu
    sa, sb = np.sqrt(ga - ma ** 2), np.sqrt(gb - mb ** 2)
    diff = ma / sa - mb / sb
    grad = np.array([ga / (ga - ma ** 2) ** 1.5, -gb / (gb - mb ** 2) ** 1.5,
                     -0.5 * ma / (ga - ma ** 2) ** 1.5, 0.5 * mb / (gb - mb ** 2) ** 1.5])
    u = y - mu
    lags = int(np.floor(4 * (T / 100) ** (2 / 9)))
    psi = u.T @ u / T
    for L in range(1, lags + 1):
        g = u[L:].T @ u[:-L] / T
        psi += (1 - L / (lags + 1)) * (g + g.T)
    se = np.sqrt(grad @ psi @ grad / T)
    p = 2 * (1 - stats.norm.cdf(abs(diff) / se)) if se > 0 else np.nan
    return diff * np.sqrt(12), p


def stationary_bootstrap(a: np.ndarray, b: np.ndarray, reps=2000, mean_block=6, seed=7) -> dict:
    """Politis-Romano stationary bootstrap of the difference in annualised
    mean return and in maximum drawdown between two monthly return series."""
    rng = np.random.default_rng(seed)
    T = len(a)
    p = 1.0 / mean_block
    d_mean, d_dd = [], []
    for _ in range(reps):
        idx = np.empty(T, dtype=int)
        idx[0] = rng.integers(T)
        for t in range(1, T):
            idx[t] = rng.integers(T) if rng.random() < p else (idx[t - 1] + 1) % T
        ra, rb = a[idx], b[idx]
        d_mean.append((ra.mean() - rb.mean()) * 12)
        d_dd.append(max_drawdown(ra[:, None])[0] - max_drawdown(rb[:, None])[0])
    d_mean, d_dd = np.array(d_mean), np.array(d_dd)

    def two_sided(d):
        return float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))
    return {"mean_diff": (a.mean() - b.mean()) * 12, "mean_ci": np.percentile(d_mean, [2.5, 97.5]).tolist(),
            "mean_p": two_sided(d_mean),
            "dd_diff": float(max_drawdown(a[:, None])[0] - max_drawdown(b[:, None])[0]),
            "dd_ci": np.percentile(d_dd, [2.5, 97.5]).tolist(), "dd_p": two_sided(d_dd)}


def deflated_sharpe(best: np.ndarray, all_sharpes: np.ndarray) -> float:
    """Bailey & Lopez de Prado (2014) deflated Sharpe ratio of the selected
    version, on monthly excess returns, given every version's monthly Sharpe."""
    T = len(best)
    sr = best.mean() / best.std(ddof=1)
    N = len(all_sharpes)
    V = np.var(all_sharpes, ddof=1)
    g = 0.5772156649
    sr0 = np.sqrt(V) * ((1 - g) * stats.norm.ppf(1 - 1 / N) + g * stats.norm.ppf(1 - 1 / (N * np.e)))
    sk = stats.skew(best); ku = stats.kurtosis(best, fisher=False)
    z = (sr - sr0) * np.sqrt(T - 1) / np.sqrt(1 - sk * sr + (ku - 1) / 4 * sr ** 2)
    return float(stats.norm.cdf(z))
