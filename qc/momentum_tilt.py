# QuantConnect (LEAN) illustration of the tournament's surviving idea in tradable ETFs.
# NOT the strategy tested in the paper (which uses the Ken French momentum factor, a long-short
# portfolio); this is a long-only translation for readers who want something they can trade:
#   hold the market (SPY) plus a momentum tilt (MTUM minus SPY) whose size is set monthly to
#   target 5% tracking-error volatility over the last 126 days, capped at a full switch into MTUM,
#   and switched off (SPY only) when the market's 24-month return is negative.
# Paste into a new Python project on quantconnect.com and press Backtest.
from AlgorithmImports import *
import numpy as np


class MomentumTiltBearSwitch(QCAlgorithm):

    def initialize(self):
        self.set_start_date(2014, 6, 1)          # MTUM lists in April 2013; 126 days of history first
        self.set_end_date(2026, 10, 30)
        self.set_cash(1_000_000)
        self.target_te = float(self.get_parameter("target_te", "0.05"))
        self.use_switch = self.get_parameter("bear_switch", "on") == "on"
        self.spy = self.add_equity("SPY", Resolution.DAILY).symbol
        self.mtum = self.add_equity("MTUM", Resolution.DAILY).symbol
        self.set_benchmark(self.spy)
        self.schedule.on(self.date_rules.month_end(self.spy),
                         self.time_rules.before_market_close(self.spy, 10), self.rebalance)
        self.started = False

    def on_data(self, data):
        if not self.started and data.contains_key(self.spy):
            self.set_holdings(self.spy, 1.0)
            self.started = True

    def rebalance(self):
        h = self.history([self.spy, self.mtum], 520, Resolution.DAILY)   # closes up to yesterday
        if h.empty:
            return
        px = h["close"].unstack(level=0).dropna()
        if len(px) < 130:
            return
        r = px.pct_change().dropna()
        te = (r[self.mtum] - r[self.spy]).tail(126).std() * np.sqrt(252)
        tilt = float(np.clip(self.target_te / te, 0.0, 1.0)) if te > 0 else 0.0
        bear = len(px) >= 505 and px[self.spy].iloc[-1] / px[self.spy].iloc[-505] - 1 < 0
        if self.use_switch and bear:
            tilt = 0.0
        self.plot("Tilt", "momentum", tilt)
        self.set_holdings([PortfolioTarget(self.spy, 1 - tilt), PortfolioTarget(self.mtum, tilt)])
