# QuantConnect (LEAN) version of the state-dependent rebalancing band.
# Paste this file into a new Python project on quantconnect.com and press Backtest.
# Set the parameter `rule` to `state_band` (default) or `strategic` to run the
# Strategic Rebalancing benchmark on the same data, fees and dates.
# Parameters default to the values frozen in configs/chosen.json for test C1 (SPY / BIL).
from AlgorithmImports import *
import numpy as np


class StateDependentBand(QCAlgorithm):

    def initialize(self):
        self.set_start_date(2008, 1, 1)
        self.set_end_date(2026, 10, 30)
        self.set_cash(1_000_000)
        self.rule = self.get_parameter("rule", "state_band")
        self.target = float(self.get_parameter("target", "0.60"))
        self.delta0 = float(self.get_parameter("delta0", "0.10"))
        self.a = float(self.get_parameter("a", "0.10"))
        self.b = float(self.get_parameter("b", "0.0"))
        self.c = float(self.get_parameter("c", "0.0"))
        self.buy_cost = float(self.get_parameter("buy_cost", "0.0003"))
        self.risky = self.add_equity(self.get_parameter("risky", "SPY"), Resolution.DAILY).symbol
        self.safe = self.add_equity(self.get_parameter("safe", "BIL"), Resolution.DAILY).symbol
        self.set_benchmark(self.risky)
        self.started = False
        self.schedule.on(self.date_rules.month_end(self.risky),
                         self.time_rules.before_market_close(self.risky, 10), self.check)

    def on_data(self, data):
        if not self.started and data.contains_key(self.risky) and data.contains_key(self.safe):
            self.set_holdings([PortfolioTarget(self.risky, self.target),
                               PortfolioTarget(self.safe, 1 - self.target)])
            self.started = True

    # ---- signals, from closes up to yesterday --------------------------------
    def signals(self):
        h = self.history([self.risky, self.safe], 900, Resolution.DAILY)
        if h.empty:
            return None
        px = h["close"].unstack(level=0).dropna()
        if len(px) < 800:
            return None
        lr = np.log(px).diff().dropna()
        L = np.cumsum((lr[self.risky] - lr[self.safe]).values)
        end = len(L) - 1
        T = np.mean([1.0 if L[end] - L[end - k] > 0 else -1.0 for k in (21, 63, 252)])
        T12 = L[end] - L[end - 252]
        pts = L[end - 5 * 156:end + 1:5]
        wk = np.diff(pts); wk = wk - wk.mean()
        cs = np.concatenate([[0.0], np.cumsum(wk)])
        r4 = cs[4:] - cs[:-4]
        vr = np.mean(r4 ** 2) / (4 * np.mean(wk ** 2))
        M = float(np.clip(1 - vr, -0.5, 0.5))
        return T, M, T12

    def weight(self):
        total = self.portfolio.total_portfolio_value
        return self.portfolio[self.risky].holdings_value / total if total > 0 else self.target

    def check(self):
        if not self.started:
            return
        s = self.signals()
        if s is None:
            return
        T, M, T12 = s
        w = self.weight()
        if self.rule == "strategic":
            new = self.target if T12 >= 0 else None
        else:
            d_sell = np.clip(self.delta0 + self.a * max(T, 0) - self.b * M, 0.01, 0.20)
            d_buy = np.clip(self.delta0 + self.a * max(-T, 0) - self.b * M + self.c * self.buy_cost, 0.01, 0.20)
            lo, hi = self.target - d_buy, self.target + d_sell
            new = hi if w > hi else lo if w < lo else None
        self.plot("Weight", "risky", w)
        if new is not None and abs(new - w) > 1e-4:
            self.set_holdings([PortfolioTarget(self.risky, new), PortfolioTarget(self.safe, 1 - new)])
