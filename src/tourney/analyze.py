"""Post-holdout analysis. Selection is fixed (configs/tournament_chosen_variants.json,
configs/tournament_choice.json); nothing here chooses anything. It (1) runs every
pre-registered variant on the holdout years for transparency, and (2) saves daily
series for the shortlisted momentum strategy and its ablations over all years."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from . import strategies as S
from .engine import simulate, stats_of
from .run import ROOT, as_decider, load, run_one, variants, window

import yaml


def main(data=ROOT / "data" / "clean", out=ROOT / "results" / "tourney"):
    cfg = yaml.safe_load((ROOT / "configs" / "tournament.yaml").read_text())["candidates"]
    etf, ff = load(Path(data))
    rows = []
    for name, c in cfg.items():
        for p in variants(c["grid"]):
            res, rf = run_one(name, p, etf, ff, c["holdout"], c["cost"])
            rows.append({"candidate": name, "params": json.dumps(p), **stats_of(res, rf)})
    pd.DataFrame(rows).to_csv(out / "holdout_variants.csv", index=False)

    # momentum: chosen strategy and ablations, every year from 1928
    c = cfg["T4_vm_momentum"]
    p = json.loads((ROOT / "configs" / "tournament_chosen_variants.json").read_text())["T4_vm_momentum"]
    span = ["1928-01-01", "end"]
    series = {}
    for label, kw in [("chosen", dict(lookback_days=p["lookback_days"], filter=p["filter"])),
                      ("vol_only", dict(lookback_days=p["lookback_days"], filter="none")),
                      ("bear_only", dict(lookback_days=p["lookback_days"], filter="bear", scaled=False)),
                      ("plain", dict(lookback_days=63, filter="none", scaled=False))]:
        R, rf, obj = S.t4_momentum(ff, **kw)
        widx = window(R, span)
        res = simulate(R.loc[widx], rf, as_decider(obj, R)(widx), c["cost"])
        series[f"{label}_r"] = res["r"]
        series[f"{label}_w"] = res["exposure"]
    df = pd.DataFrame(series)
    df["rf"] = ff["rf"].reindex(df.index)
    df["mkt"] = ff["mkt"].reindex(df.index)
    df.to_csv(out / "t4_daily.csv", float_format="%.8g")
    print("saved holdout_variants.csv and t4_daily.csv")


if __name__ == "__main__":
    main()
