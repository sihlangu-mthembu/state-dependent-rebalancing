"""Training (parameter choice) and holdout runs for every test."""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import backtest as bt
from . import metrics as mt
from .signals import check_days, relative_log_index, signals_at

ROOT = Path(__file__).resolve().parents[2]


def load_design(path=ROOT / "configs" / "design.yaml") -> dict:
    import yaml
    return yaml.safe_load(Path(path).read_text())


def grid(cfg) -> pd.DataFrame:
    g = cfg["grid"]
    rows = list(itertools.product(g["delta0"], g["a"], g["b"], g["c"]))
    return pd.DataFrame(rows, columns=["delta0", "a", "b", "c"])


class Setup:
    """One test: its market, signals and train / holdout windows."""

    def __init__(self, cfg: dict, key: str, data_dir: Path, check: str | None = None):
        self.cfg, self.key = cfg, key
        t = cfg["tests"][key]
        self.t = t
        df = pd.read_csv(Path(data_dir) / t["file"], index_col=0, parse_dates=True).sort_index()
        df = df.dropna()
        self.m = bt.Market.from_frame(df, t["buy_cost"], t["sell_cost"], t.get("tax"))
        dates = self.m.dates
        self.L = relative_log_index(self.m.risky, self.m.safe)
        self.check = check or cfg["check"]
        self.mask = check_days(dates, self.check)
        self.sig = signals_at(self.L, self.mask, cfg)
        self.month_mask = check_days(dates, "month_end") if self.check == "month_end" else self.mask
        self.quarter_mask = check_days(dates, "quarter_end")
        s0 = cfg["warmup_days"]
        if t.get("start"):
            s0 = max(s0, int(np.searchsorted(dates, pd.Timestamp(t["start"]))))
        self.s0, self.end = s0, len(dates)
        if t["train_end"] == "half":
            self.split = s0 + (self.end - s0) // 2
        else:
            self.split = int(np.searchsorted(dates, pd.Timestamp(t["train_end"]), side="right"))
        self.target = cfg["target_weight"]

    def window(self, part: str):
        return (self.s0, self.split) if part == "train" else (self.split, self.end)

    # -- runs ------------------------------------------------------------
    def run_band(self, params: pd.DataFrame, part: str, m=None, target=None):
        m = m or self.m
        s, e = self.window(part)
        tgt = np.full(len(params), self.target) if target is None else np.asarray(target, float)
        dec = bt.band_decider(m, self.sig, tgt, params.delta0.values, params.a.values,
                              params.b.values, params.c.values, tuple(self.cfg["edge_clip"]))
        return bt.run(m, s, e, dec, len(params), tgt, labels=list(params.index))

    def run_named(self, name: str, part: str, m=None, target=None, fixed_delta=None):
        m = m or self.m
        s, e = self.window(part)
        tgt = np.array([self.target if target is None else target], float)
        if name == "buy_and_hold":
            dec = bt.hold_decider()
        elif name == "monthly":
            dec = bt.calendar_decider(self.month_mask if self.check == "month_end" else self.mask, tgt)
        elif name == "quarterly":
            dec = bt.calendar_decider(self.quarter_mask, tgt)
        elif name == "strategic_rebalancing":
            dec = bt.strategic_decider(self.sig, tgt)
        elif name == "fixed_band":
            z = np.zeros(1)
            dec = bt.band_decider(m, self.sig, tgt, np.array([fixed_delta]), z, z, z,
                                  tuple(self.cfg["edge_clip"]))
        elif name == "crowd_2pct":
            # a standard institutional rule: back to target whenever 2 points off
            def dec(i, w, _t=tgt):
                if not self.mask[i]:
                    return None
                return np.where(np.abs(w - _t) > 0.02, _t, w)
        else:
            raise ValueError(name)
        return bt.run(m, s, e, dec, 1, tgt, labels=[name])

    def bench(self, part: str):
        """Cost-free monthly rebalance to target: the yardstick for the breakdown."""
        free = bt.Market(self.m.dates, self.m.risky, self.m.safe, self.m.rf, 0.0, 0.0,
                         np.zeros(len(self.m.dates)))
        return self.run_named("monthly", part, m=free)

    def rf(self, part):
        s, e = self.window(part)
        return self.m.rf[s:e]


def neighbourhood_choice(values: np.ndarray, shape: tuple) -> int:
    """Index of the grid point with the best average over its neighbours."""
    v = values.reshape(shape)
    best, best_idx = -np.inf, None
    for idx in itertools.product(*[range(n) for n in shape]):
        sl = tuple(slice(max(0, k - 1), min(n, k + 2)) for k, n in zip(idx, shape))
        avg = np.nanmean(v[sl])
        if avg > best:
            best, best_idx = avg, idx
    return int(np.ravel_multi_index(best_idx, shape))


def train(cfg: dict, key: str, data_dir: Path) -> dict:
    S = Setup(cfg, key, data_dir)
    G = grid(cfg)
    run = S.run_band(G, "train")
    summ = mt.summary(run, S.rf("train"), S.target)
    shape = tuple(len(cfg["grid"][k]) for k in ("delta0", "a", "b", "c"))
    k = neighbourhood_choice(summ.sharpe.to_numpy(), shape)
    fixed = G[(G.a == 0) & (G.b == 0) & (G.c == 0)]
    fk = neighbourhood_choice(summ.sharpe.loc[fixed.index].to_numpy(), (len(fixed),))
    mo = mt.monthly(run.r, run.dates)
    rf_m = mt.monthly(S.rf("train")[:, None], run.dates).iloc[:, 0]
    ex = mo.sub(rf_m, axis=0)
    monthly_sharpes = (ex.mean() / ex.std(ddof=1)).to_numpy()
    dsr = mt.deflated_sharpe(ex.iloc[:, k].to_numpy(), monthly_sharpes)
    return {
        "test": key,
        "train": [str(S.m.dates[S.s0].date()), str(S.m.dates[S.split - 1].date())],
        "holdout": [str(S.m.dates[S.split].date()), str(S.m.dates[S.end - 1].date())],
        "chosen": {c: float(G.loc[k, c]) for c in G.columns},
        "chosen_index": int(k),
        "fixed_delta0": float(fixed.iloc[fk].delta0),
        "train_sharpe_chosen": float(summ.sharpe.iloc[k]),
        "train_sharpe_best": float(summ.sharpe.max()),
        "deflated_sharpe_train": dsr,
        "train_grid_sharpe": summ.sharpe.round(4).tolist(),
    }


def match_average_risk(S: Setup, make_run, goal: float, lo=0.3, hi=0.9, iters=18):
    """Shift the target until the run's average weight equals `goal`."""
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        r = make_run(mid)
        if r.w.mean() < goal:
            lo = mid
        else:
            hi = mid
    return make_run(0.5 * (lo + hi)), 0.5 * (lo + hi)


def worst_drawdowns(r: np.ndarray, dates, n=5):
    """Peak-to-trough windows of the n deepest non-overlapping drawdowns."""
    wealth = np.cumprod(1 + r)
    out, used = [], np.zeros(len(r), bool)
    peak_idx = np.zeros(len(r), int)
    p = 0
    for t in range(len(r)):
        if wealth[t] >= wealth[p]:
            p = t
        peak_idx[t] = p
    dd = wealth / wealth[peak_idx] - 1
    order = np.argsort(dd)
    for t in order:
        if len(out) == n or dd[t] >= 0:
            break
        s = peak_idx[t]
        if used[s:t + 1].any():
            continue
        used[s:t + 1] = True
        out.append((s, t, float(dd[t])))
    return out


def holdout(cfg: dict, key: str, data_dir: Path, chosen: dict) -> dict:
    S = Setup(cfg, key, data_dir)
    G = grid(cfg)
    k = chosen["chosen_index"]
    fd = chosen["fixed_delta0"]
    part = "holdout"
    bench = S.bench(part)
    rf = S.rf(part)
    s, e = S.window(part)

    allv = S.run_band(G, part)
    grid_summ = mt.summary(allv, rf, S.target)
    named = {n: S.run_named(n, part, fixed_delta=fd) for n in
             ["buy_and_hold", "monthly", "quarterly", "fixed_band", "strategic_rebalancing", "crowd_2pct"]}
    ours = S.run_band(G.loc[[k]], part)
    ours.labels = ["state_band"]
    runs = {"state_band": ours, **named}

    table = pd.concat([mt.summary(r, rf, S.target) for r in runs.values()])
    decomp = pd.concat([mt.decompose(r, bench, S.m.risky, S.m.safe, s) for r in runs.values()])

    # monthly excess returns for tests
    def mex(r):
        mo = mt.monthly(r.r, r.dates).iloc[:, 0]
        rf_m = mt.monthly(rf[:, None], r.dates).iloc[:, 0]
        return mo - rf_m, mo
    ex_o, mo_o = mex(ours)
    ex_sr, mo_sr = mex(named["strategic_rebalancing"])
    ex_fb, mo_fb = mex(named["fixed_band"])
    tests = {
        "sharpe_vs_sr": mt.sharpe_diff_test(ex_o.values, ex_sr.values),
        "sharpe_vs_fixed": mt.sharpe_diff_test(ex_o.values, ex_fb.values),
        "boot_vs_sr": mt.stationary_bootstrap(mo_o.values, mo_sr.values, **{
            "reps": cfg["robustness"]["bootstrap"]["reps"],
            "mean_block": cfg["robustness"]["bootstrap"]["mean_block_months"],
            "seed": cfg["robustness"]["bootstrap"]["seed"]}),
    }

    # regimes: signals known at the start of each month
    months = mo_o.index
    sig = S.sig
    check_dates = S.m.dates[sig.index.values]
    st = pd.DataFrame({"T": sig["T"].values, "M": sig["M"].values},
                      index=check_dates.to_period("M") + 1)
    st = st[~st.index.duplicated()].reindex(months)
    med = st["M"].median()
    diff = (mo_o - mo_sr)
    reg = []
    for tlab, tcond in [("up", st["T"] > 0), ("down", st["T"] < 0)]:
        for mlab, mcond in [("choppy", st["M"] >= med), ("persistent", st["M"] < med)]:
            sel = tcond & mcond
            reg.append({"trend": tlab, "moves": mlab, "months": int(sel.sum()),
                        "gain_vs_sr_pm": float(diff[sel].mean()) if sel.any() else np.nan})

    # heatmaps: holdout Sharpe minus SR's across the grid, others at the chosen values
    sr_sharpe = float(table.loc["strategic_rebalancing", "sharpe"])
    ch = chosen["chosen"]
    heat = grid_summ.join(G)
    heat["gain"] = heat.sharpe - sr_sharpe
    hm_a = heat[(heat.b == ch["b"]) & (heat.c == ch["c"])].pivot(index="a", columns="delta0", values="gain")
    hm_b = heat[(heat.a == ch["a"]) & (heat.c == ch["c"])].pivot(index="b", columns="delta0", values="gain")

    # robustness
    rob = {}
    m2 = S.m.scaled_costs(2.0)
    dbl = {"state_band": S.run_band(G.loc[[k]], part, m=m2),
           "fixed_band": S.run_named("fixed_band", part, m=m2, fixed_delta=fd),
           "strategic_rebalancing": S.run_named("strategic_rebalancing", part, m=m2),
           "monthly": S.run_named("monthly", part, m=m2)}
    rob["double_costs"] = pd.concat([mt.summary(r, rf, S.target) for r in dbl.values()])
    rob["double_costs"].index = list(dbl.keys())

    goal = bench.w.mean()
    matched = {}
    mk = {"state_band": lambda tg: S.run_band(G.loc[[k]], part, target=[tg]),
          "fixed_band": lambda tg: S.run_named("fixed_band", part, target=tg, fixed_delta=fd),
          "strategic_rebalancing": lambda tg: S.run_named("strategic_rebalancing", part, target=tg)}
    rows = []
    for n, f in mk.items():
        r, tg = match_average_risk(S, f, goal)
        sm = mt.summary(r, rf, tg)
        sm.index = [n]; sm["target_used"] = tg
        rows.append(sm)
    rob["same_risk"] = pd.concat(rows)

    if cfg["robustness"].get("mid_month"):
        Smid = Setup(cfg, key, data_dir, check="mid_month")
        mid = {"state_band": Smid.run_band(G.loc[[k]], part),
               "fixed_band": Smid.run_named("fixed_band", part, fixed_delta=fd),
               "strategic_rebalancing": Smid.run_named("strategic_rebalancing", part),
               "monthly": Smid.run_named("monthly", part)}
        rob["mid_month"] = pd.concat([mt.summary(r, Smid.rf(part), S.target) for r in mid.values()])
        rob["mid_month"].index = list(mid.keys())

    # worst drawdowns of the cost-free 60/40-style benchmark
    wd = []
    for (a0, b0, depth) in worst_drawdowns(bench.r[:, 0], bench.dates):
        row = {"peak": str(bench.dates[a0].date()), "trough": str(bench.dates[b0].date()),
               "benchmark": depth}
        for n, r in runs.items():
            row[n] = float(np.prod(1 + r.r[a0 + 1:b0 + 1, 0]) - 1)
        wd.append(row)

    # predictability: do our trades coincide with a standard investor's?
    our_tr = np.sign(ours.trade[:, 0])
    crowd = np.sign(named["crowd_2pct"].trade[:, 0])
    mon = np.sign(named["monthly"].trade[:, 0])
    traded = our_tr != 0
    pred = {"our_trades": int(traded.sum()),
            "share_same_as_crowd_2pct": float((crowd[traded] == our_tr[traded]).mean()) if traded.any() else np.nan,
            "share_same_as_monthly": float((mon[traded] == our_tr[traded]).mean()) if traded.any() else np.nan,
            "crowd_trades": int((crowd != 0).sum())}

    monthly_returns = pd.concat({n: mt.monthly(r.r, r.dates).iloc[:, 0] for n, r in runs.items()}, axis=1)
    monthly_returns["benchmark"] = mt.monthly(bench.r, bench.dates).iloc[:, 0]
    return {"monthly": monthly_returns, "table": table, "decomp": decomp, "tests": tests, "regimes": pd.DataFrame(reg),
            "heat_a": hm_a, "heat_b": hm_b, "robust": rob, "worst_dd": pd.DataFrame(wd),
            "predictability": pred, "sr_sharpe": sr_sharpe,
            "window": [str(bench.dates[0].date()), str(bench.dates[-1].date())],
            "grid_holdout_sharpe": grid_summ.sharpe.round(4).tolist()}


def save_holdout(res: dict, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    res["table"].to_csv(out / "table.csv")
    res["monthly"].to_csv(out / "monthly.csv")
    res["decomp"].to_csv(out / "decomp.csv")
    res["regimes"].to_csv(out / "regimes.csv", index=False)
    res["heat_a"].to_csv(out / "heat_a.csv")
    res["heat_b"].to_csv(out / "heat_b.csv")
    res["worst_dd"].to_csv(out / "worst_dd.csv", index=False)
    for n, df in res["robust"].items():
        df.to_csv(out / f"robust_{n}.csv")
    extra = {"tests": res["tests"], "predictability": res["predictability"],
             "sr_sharpe": res["sr_sharpe"], "window": res["window"],
             "grid_holdout_sharpe": res["grid_holdout_sharpe"]}
    (out / "summary.json").write_text(json.dumps(extra, indent=2, default=float))
