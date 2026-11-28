"""python -m tourney.run {train|holdout} [--data DIR] [--out DIR]"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import strategies as S
from .engine import deflated_sharpe, simulate, stats_of

ROOT = Path(__file__).resolve().parents[2]


def load(data: Path):
    etf = pd.read_csv(data / "t_etf.csv", index_col=0, parse_dates=True).sort_index()
    ff = pd.read_csv(data / "t_ff.csv", index_col=0, parse_dates=True).sort_index()
    return etf, ff


def window(R: pd.DataFrame, span):
    a = pd.Timestamp(span[0])
    b = R.index[-1] if span[1] == "end" else pd.Timestamp(span[1])
    return R.index[(R.index >= a) & (R.index <= b)]


def as_decider(obj, R):
    if callable(obj):
        return obj
    tgt = obj.reindex(R.index).to_numpy(float)
    idx = R.index

    def decide_for(widx):
        pos = idx.get_indexer(widx)

        def decide(t, w):
            row = tgt[pos[t]]
            return None if np.all(np.isnan(row)) else row
        return decide
    return decide_for


def build(name, p, etf, ff, bench=False):
    if name == "T1_flow":
        return None if bench else S.t1_flow(etf, ff, **p)
    if name == "T2_tom":
        if bench:
            R = ff[["mkt"]]
            return R, ff["rf"], pd.DataFrame(1.0, index=R.index, columns=["mkt"])
        return S.t2_tom(ff, **p)
    if name == "T3_btc_demon":
        return S.t3_btc(etf, ff, w=p["w"], delta=0.0, trend_delay=False) if bench else S.t3_btc(etf, ff, **p)
    if name == "T4_vm_momentum":
        return S.t4_momentum(ff, 63, "none", scaled=False) if bench else S.t4_momentum(ff, **p)
    if name == "T5_vm_market":
        return S.t5_market(ff, 21, 1.0, False, scaled=False) if bench else S.t5_market(ff, **p)
    if name == "T6_tsmom":
        return S.t6_tsmom(etf, ff, 12, False, False, benchmark=True) if bench else S.t6_tsmom(etf, ff, **p)
    raise ValueError(name)


def run_one(name, p, etf, ff, span, cost, bench=False):
    b = build(name, p, etf, ff, bench)
    if b is None:   # cash benchmark
        return None
    R, rf, obj = b
    widx = window(R.dropna(how="all"), span)
    dec = as_decider(obj, R)(widx)
    res = simulate(R.loc[widx], rf, dec, cost)
    return res, rf


def variants(grid):
    keys = list(grid)
    for combo in itertools.product(*[grid[k] for k in keys]):
        yield dict(zip(keys, combo))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["train", "holdout"])
    ap.add_argument("--data", default=str(ROOT / "data" / "clean"))
    ap.add_argument("--out", default=str(ROOT / "results" / "tourney"))
    a = ap.parse_args()
    cfg = yaml.safe_load((ROOT / "configs" / "tournament.yaml").read_text())["candidates"]
    etf, ff = load(Path(a.data))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    if a.step == "train":
        rows = []
        for name, c in cfg.items():
            for p in variants(c["grid"]):
                res, rf = run_one(name, p, etf, ff, c["train"], c["cost"])
                st = stats_of(res, rf)
                rows.append({"candidate": name, "params": json.dumps(p), **st,
                             "first": str(res.index[0].date()), "last": str(res.index[-1].date()), "days": len(res)})
                print(name, p, f"Sharpe {st['sharpe']:.2f} CAGR {st['cagr']:.3f} DD {st['max_dd']:.2f}", flush=True)
        df = pd.DataFrame(rows)
        all_sr = df["sharpe"].to_numpy()
        df["dsr_all"] = [deflated_sharpe(r.sharpe, r.days, r.skew, r.kurt, all_sr) for r in df.itertuples()]
        df.to_csv(out / "train_variants.csv", index=False)
        board, chosen = [], {}
        for name, c in cfg.items():
            d = df[df.candidate == name]
            best = d.loc[d.sharpe.idxmax()]
            p = json.loads(best.params)
            bres = run_one(name, p, etf, ff, c["train"], c["cost"], bench=True)
            bst = stats_of(*bres) if bres else {"sharpe": 0.0, "cagr": np.nan, "max_dd": 0.0}
            short = bool(best.sharpe > bst["sharpe"] and best.dsr_all > 0.90)
            chosen[name] = p
            board.append({"candidate": name, "name": c["name"], "params": best.params,
                          "train": f"{best['first']} to {best['last']}", "sharpe": best.sharpe, "cagr": best.cagr,
                          "vol": best.vol, "max_dd": best.max_dd, "turnover_pa": best.turnover_pa,
                          "bench_sharpe": bst["sharpe"], "bench_cagr": bst["cagr"], "bench_max_dd": bst["max_dd"],
                          "dsr_all": best.dsr_all, "variants": len(d),
                          "median_variant_sharpe": d.sharpe.median(), "shortlist": short})
        lb = pd.DataFrame(board).sort_values("dsr_all", ascending=False)
        lb.to_csv(out / "leaderboard.csv", index=False)
        (out / "chosen_variants.json").write_text(json.dumps(chosen, indent=2))
        print(lb[["candidate", "params", "sharpe", "bench_sharpe", "dsr_all", "max_dd", "shortlist"]].to_string())

    else:
        choice = json.loads((ROOT / "configs" / "tournament_choice.json").read_text())
        chosen = json.loads((ROOT / "configs" / "tournament_chosen_variants.json").read_text())
        rows = []
        for name, c in cfg.items():
            p = chosen[name]
            res, rf = run_one(name, p, etf, ff, c["holdout"], c["cost"])
            st = stats_of(res, rf)
            bres = run_one(name, p, etf, ff, c["holdout"], c["cost"], bench=True)
            bst = stats_of(*bres) if bres else {"sharpe": 0.0, "cagr": np.nan, "max_dd": 0.0}
            res.to_csv(out / f"holdout_daily_{name}.csv")
            if bres:
                bres[0].to_csv(out / f"holdout_daily_{name}_bench.csv")
            rows.append({"candidate": name, "finalist": name == choice["finalist"], "params": json.dumps(p),
                         **{k: st[k] for k in ["cagr", "vol", "sharpe", "max_dd", "turnover_pa", "avg_exposure"]},
                         "bench_sharpe": bst["sharpe"], "bench_cagr": bst["cagr"], "bench_max_dd": bst["max_dd"],
                         "first": str(res.index[0].date()), "last": str(res.index[-1].date())})
        df = pd.DataFrame(rows)
        df.to_csv(out / "holdout.csv", index=False)
        print(df.to_string())


if __name__ == "__main__":
    main()
