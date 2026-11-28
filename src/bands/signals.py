"""State signals for the band. Every signal for a trade at the close of day i
uses data up to the close of day i - 1 only."""
from __future__ import annotations

import numpy as np
import pandas as pd


def relative_log_index(risky: np.ndarray, safe: np.ndarray) -> np.ndarray:
    """Cumulative log return of the risky sleeve over the safe sleeve."""
    return np.cumsum(np.log1p(risky) - np.log1p(safe))


def check_days(dates: pd.DatetimeIndex, kind: str = "month_end") -> np.ndarray:
    """Boolean mask of the days on which the rule may trade."""
    s = pd.Series(np.arange(len(dates)), index=dates)
    key = dates.to_period("M")
    if kind == "month_end":
        idx = s.groupby(key).max().to_numpy()
    elif kind == "mid_month":
        # first trading day on or after the 15th of each month
        on_or_after = s[dates.day >= 15]
        idx = on_or_after.groupby(on_or_after.index.to_period("M")).min().to_numpy()
    elif kind == "quarter_end":
        idx = s.groupby(dates.to_period("Q")).max().to_numpy()
    else:
        raise ValueError(kind)
    mask = np.zeros(len(dates), dtype=bool)
    mask[idx] = True
    return mask


def trend_score(L: np.ndarray, i: int, lags=(21, 63, 252)) -> float:
    """Average sign of the relative return over each lag, ending at day i - 1."""
    end = i - 1
    vals = []
    for lag in lags:
        start = end - lag
        if start < 0:
            return np.nan
        d = L[end] - L[start]
        vals.append(1.0 if d > 0 else -1.0)
    return float(np.mean(vals))


def variance_ratio(weekly: np.ndarray, q: int) -> float:
    """Lo-MacKinlay variance ratio with overlapping q-period sums."""
    r = weekly - weekly.mean()
    var1 = np.mean(r ** 2)
    if var1 <= 0:
        return 1.0
    cs = np.concatenate([[0.0], np.cumsum(r)])
    rq = cs[q:] - cs[:-q]
    return float(np.mean(rq ** 2) / (q * var1))


def choppiness_score(L: np.ndarray, i: int, window_weeks=156, horizon=4, cap=0.5) -> float:
    """1 - VR(horizon) of weekly relative returns over the window, ending at day i - 1.
    Positive: moves tend to reverse. Negative: moves persist."""
    end = i - 1
    start = end - 5 * window_weeks
    if start < 0:
        return np.nan
    pts = L[start:end + 1:5]
    weekly = np.diff(pts)
    vr = variance_ratio(weekly, horizon)
    return float(np.clip(1.0 - vr, -cap, cap))


def signals_at(L: np.ndarray, mask: np.ndarray, cfg: dict) -> pd.DataFrame:
    """Trend, choppiness and 12-month trend sign on each check day."""
    sig = cfg["signals"]
    rows = []
    for i in np.flatnonzero(mask):
        rows.append({
            "i": i,
            "T": trend_score(L, i, tuple(sig["trend_lags_days"])),
            "M": choppiness_score(L, i, sig["choppiness"]["window_weeks"],
                                  sig["choppiness"]["horizon_weeks"], sig["choppiness"]["cap"]),
            "T12": trend_score(L, i, (252,)),
        })
    return pd.DataFrame(rows).set_index("i")
