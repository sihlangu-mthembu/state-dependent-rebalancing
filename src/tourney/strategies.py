"""The six pre-registered candidates. Each `build_*` returns (R, rf, decide_factory)
where decide_factory(window_index) gives the engine's callback for that window.
Every signal for a decision at the close of day t uses data up to the close of t-1."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _month_position(idx: pd.DatetimeIndex):
    """Trading days before month end (0 = last day) and day number in month (1 = first)."""
    per = idx.to_period("M")
    s = pd.Series(np.arange(len(idx)), index=idx)
    g = s.groupby(per)
    from_end = (g.transform("max") - s).to_numpy()
    from_start = (s - g.transform("min")).to_numpy() + 1
    return from_end, from_start


def _lag(x: pd.Series) -> pd.Series:
    return x.shift(1)


def cash_series(etf: pd.DataFrame, ff: pd.DataFrame) -> pd.Series:
    rf = ff["rf"].reindex(etf.index)
    return etf["BIL"].where(etf["BIL"].notna(), rf).fillna(0.0)


# ---- T1: month-end rebalancing flows -------------------------------------------

def t1_flow(etf, ff, k, reversal_days, threshold):
    R = etf[["SPY", "TLT"]]
    rf = cash_series(etf, ff)
    idx = R.index
    from_end, from_start = _month_position(idx)
    per = idx.to_period("M")
    lr = np.log1p(R.fillna(0.0))
    mtd = lr.groupby(per).cumsum()                     # through day t
    gap = _lag(mtd["SPY"] - mtd["TLT"])                # through t-1
    # gap of a day t-1 in the previous month must not leak: reset at month start
    first = from_start == 1
    gap[first] = 0.0
    target = pd.DataFrame(np.nan, index=idx, columns=["SPY", "TLT"])
    state = {"sign": 0.0}
    tgt = np.full((len(idx), 2), np.nan)
    sign = 0.0
    rev_left = 0
    for t in range(len(idx)):
        if from_end[t] == k:
            g = gap.iloc[t]
            sign = 0.0 if (np.isnan(g) or abs(g) <= threshold) else np.sign(g)
            tgt[t] = [-sign, sign]                     # short the winner, long the loser
        elif from_end[t] == 0 and sign != 0.0:
            if reversal_days > 0:
                tgt[t] = [sign, -sign]                 # reversal leg into the new month
                rev_left = reversal_days
            else:
                tgt[t] = [0.0, 0.0]
            sign = 0.0
        elif rev_left and from_start[t] == rev_left:
            tgt[t] = [0.0, 0.0]
            rev_left = 0
    target = pd.DataFrame(tgt, index=idx, columns=["SPY", "TLT"])
    return R, rf, target


# ---- T2: turn of the month --------------------------------------------------------

def t2_tom(ff, k, j, trend_filter):
    R = ff[["mkt"]]
    rf = ff["rf"]
    idx = R.index
    from_end, from_start = _month_position(idx)
    level = (1 + ff["mkt"]).cumprod()
    above = _lag(level > level.rolling(200).mean()).fillna(False).to_numpy()
    tgt = np.full((len(idx), 1), np.nan)
    for t in range(len(idx)):
        if from_end[t] == k:
            tgt[t] = [1.0 if (not trend_filter or above[t]) else 0.0]
        elif from_start[t] == j:
            tgt[t] = [0.0]
    return R, rf, pd.DataFrame(tgt, index=idx, columns=["mkt"])


# ---- T3: Shannon's demon on Bitcoin ---------------------------------------------

def t3_btc(etf, ff, w, delta, trend_delay):
    R = etf[["BTC-USD"]]
    rf = cash_series(etf, ff)
    idx = R.index
    from_end, _ = _month_position(idx)
    lvl = (1 + R["BTC-USD"].fillna(0.0)).cumprod()
    tr3 = _lag(lvl / lvl.shift(63) - 1).to_numpy()
    me = from_end == 0

    def decide_for(widx):
        pos = idx.get_indexer(widx)
        started = {"v": False}

        def decide(t, wcur):
            g = pos[t]
            if not started["v"]:
                started["v"] = True
                return np.array([w])
            if not me[g]:
                return None
            x = wcur[0]
            if delta == 0:
                return np.array([w])
            if x > w + delta:
                return np.array([w + delta])
            if x < w - delta:
                if trend_delay and tr3[g] < 0:
                    return None
                return np.array([w - delta])
            return None
        return decide
    return R, rf, decide_for


# ---- T4: volatility-managed momentum -------------------------------------------

def t4_momentum(ff, lookback_days, filter, scaled=True):
    R = pd.DataFrame({"umd": ff["umd"] + ff["rf"]})          # funded long-short
    rf = ff["rf"]
    idx = R.index
    from_end, _ = _month_position(idx)
    vol = _lag(ff["umd"].rolling(lookback_days).std() * np.sqrt(252))
    mlev = (1 + ff["mkt"]).cumprod()
    bear = _lag(mlev / mlev.shift(504) - 1 < 0)
    mvol = ff["mkt"].rolling(126).std() * np.sqrt(252)
    highvol = _lag(mvol > mvol.expanding(min_periods=252).median())
    expo = (0.12 / vol).clip(upper=2.0) if scaled else pd.Series(1.0, index=idx)
    if filter == "bear":
        expo = expo.where(~bear.fillna(False).astype(bool), 0.0)
    elif filter == "bear_and_highvol":
        expo = expo.where(~(bear.fillna(False).astype(bool) & highvol.fillna(False).astype(bool)), 0.0)
    tgt = np.where(from_end == 0, expo.fillna(0.0).to_numpy(), np.nan)[:, None]
    return R, rf, pd.DataFrame(tgt, index=idx, columns=["umd"])


# ---- T5: volatility-managed market -----------------------------------------------

def t5_market(ff, lookback_days, cap, trend_filter, scaled=True):
    R = ff[["mkt"]]
    rf = ff["rf"]
    idx = R.index
    from_end, _ = _month_position(idx)
    vol = _lag(ff["mkt"].rolling(lookback_days).std() * np.sqrt(252))
    lvl = (1 + ff["mkt"]).cumprod()
    above = _lag(lvl > lvl.rolling(210).mean()).fillna(False).astype(bool)
    expo = (0.16 / vol).clip(upper=cap) if scaled else pd.Series(1.0, index=idx)
    if trend_filter:
        expo = expo.where(above, 0.0)
    tgt = np.where(from_end == 0, expo.fillna(0.0).to_numpy(), np.nan)[:, None]
    return R, rf, pd.DataFrame(tgt, index=idx, columns=["mkt"])


# ---- T6: multi-asset trend following ----------------------------------------------

ASSETS = ["SPY", "EFA", "EEM", "IEF", "TLT", "GLD", "DBC", "VNQ"]


def t6_tsmom(etf, ff, lookback, vol_scale, banded, benchmark=False):
    R = etf[ASSETS]
    rf = cash_series(etf, ff)
    idx = R.index
    from_end, _ = _month_position(idx)
    lr = np.log1p(R.fillna(0.0))
    lrf = np.log1p(rf)

    def excess(days):
        return _lag(lr.rolling(days).sum().sub(lrf.rolling(days).sum(), axis=0))
    if lookback == 6:
        sig = excess(126) > 0
    elif lookback == 12:
        sig = excess(252) > 0
    else:
        sig = (np.sign(excess(21)) + np.sign(excess(63)) + np.sign(excess(252))) > 0
    vol = _lag(R.rolling(63).std() * np.sqrt(252))
    base = 1.0 / len(ASSETS)
    w = (base * (0.10 / vol).clip(upper=2.0)) if vol_scale else pd.DataFrame(base, index=idx, columns=ASSETS)
    if benchmark:
        tgt_all = pd.DataFrame(base, index=idx, columns=ASSETS)
    else:
        tgt_all = w.where(sig, 0.0).fillna(0.0)
    tg = tgt_all.to_numpy()
    me = from_end == 0

    def decide_for(widx):
        pos = idx.get_indexer(widx)

        def decide(t, wcur):
            g = pos[t]
            if t == 0:
                return tg[g]
            if not me[g]:
                return None
            if not banded:
                return tg[g]
            new = wcur.copy()
            for i in range(len(ASSETS)):
                tgi = tg[g, i]
                if (tgi == 0) != (wcur[i] == 0) or abs(wcur[i] - tgi) > 0.2 * max(tgi, 1e-12):
                    new[i] = tgi
            return new
        return decide
    return R, rf, decide_for
