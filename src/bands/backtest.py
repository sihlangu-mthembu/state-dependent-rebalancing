"""Daily engine. Weights drift with returns; on check days a rule may trade at
the close. Costs and taxes are charged on the traded fraction of the portfolio.
Many versions of one rule run side by side as columns."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Market:
    dates: pd.DatetimeIndex
    risky: np.ndarray      # daily simple returns
    safe: np.ndarray
    rf: np.ndarray         # risk-free, for Sharpe ratios
    buy_cost: float
    sell_cost: float
    tax: np.ndarray        # purchase tax rate in force on each day

    @classmethod
    def from_frame(cls, df: pd.DataFrame, buy_cost: float, sell_cost: float, tax_schedule) -> "Market":
        dates = pd.DatetimeIndex(df.index)
        tax = np.zeros(len(dates))
        for start, rate in sorted(tax_schedule or []):
            tax[dates >= pd.Timestamp(start)] = rate
        return cls(dates, df["risky"].to_numpy(float), df["safe"].to_numpy(float),
                   df["rf"].to_numpy(float), buy_cost, sell_cost, tax)

    def scaled_costs(self, k: float) -> "Market":
        return Market(self.dates, self.risky, self.safe, self.rf,
                      self.buy_cost * k, self.sell_cost * k, self.tax)


@dataclass
class Run:
    dates: pd.DatetimeIndex
    r: np.ndarray          # daily net return, days x versions
    w: np.ndarray          # risky weight held during the day
    cost: np.ndarray       # trading cost paid at that day's close
    tax: np.ndarray        # purchase tax paid at that day's close
    trade: np.ndarray      # signed change in weight at the close
    labels: list


def run(m: Market, start: int, end: int, decide, k: int, w0: np.ndarray, labels=None) -> Run:
    """Simulate days start..end-1. `decide(i, w)` returns the post-trade weights
    (length k) for day i's close, or None for no check that day."""
    n = end - start
    R = np.zeros((n, k)); W = np.zeros((n, k)); C = np.zeros((n, k))
    X = np.zeros((n, k)); D = np.zeros((n, k))
    w = np.array(w0, dtype=float).copy()
    for t, i in enumerate(range(start, end)):
        ra, rs = m.risky[i], m.safe[i]
        W[t] = w
        gross = w * ra + (1.0 - w) * rs
        w = w * (1.0 + ra) / (1.0 + gross)
        new = decide(i, w)
        cost = np.zeros(k); tax = np.zeros(k); dw = np.zeros(k)
        if new is not None:
            dw = new - w
            buy = np.clip(dw, 0, None); sell = np.clip(-dw, 0, None)
            cost = buy * m.buy_cost + sell * m.sell_cost
            tax = buy * m.tax[i]
            w = new
        # costs are paid out of end-of-day value; stored in return units so
        # that r = gross - cost - tax holds exactly
        C[t] = cost * (1.0 + gross); X[t] = tax * (1.0 + gross); D[t] = dw
        R[t] = gross - C[t] - X[t]
    return Run(m.dates[start:end], R, W, C, X, D, labels or list(range(k)))


# ---- rules -----------------------------------------------------------------

def band_decider(m: Market, sig: pd.DataFrame, target, delta0, a, b, c, clip=(0.01, 0.20)):
    """State-dependent asymmetric band; each argument may be a vector of versions."""
    target = np.asarray(target, float); delta0 = np.asarray(delta0, float)
    a = np.asarray(a, float); b = np.asarray(b, float); c = np.asarray(c, float)
    lo_c, hi_c = clip

    def decide(i, w):
        if i not in sig.index:
            return None
        T = sig.at[i, "T"]; M = sig.at[i, "M"]
        if np.isnan(T) or np.isnan(M):
            T, M = 0.0, 0.0
        tau = m.buy_cost + m.tax[i]
        d_sell = np.clip(delta0 + a * max(T, 0.0) - b * M, lo_c, hi_c)
        d_buy = np.clip(delta0 + a * max(-T, 0.0) - b * M + c * tau, lo_c, hi_c)
        return np.clip(w, target - d_buy, target + d_sell)
    return decide


def calendar_decider(mask: np.ndarray, target):
    target = np.asarray(target, float)

    def decide(i, w):
        if not mask[i]:
            return None
        return np.broadcast_to(target, w.shape).astype(float).copy()
    return decide


def strategic_decider(sig: pd.DataFrame, target):
    """Strategic Rebalancing (Rattray et al. 2020): rebalance monthly to target,
    but delay rebalancing while the 12-month relative trend is negative."""
    target = np.asarray(target, float)

    def decide(i, w):
        if i not in sig.index:
            return None
        t12 = sig.at[i, "T12"]
        if not np.isnan(t12) and t12 < 0:
            return None
        return np.broadcast_to(target, w.shape).astype(float).copy()
    return decide


def hold_decider():
    return lambda i, w: None
