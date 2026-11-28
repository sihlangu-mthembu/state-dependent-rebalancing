"""Command line: python -m bands {train|holdout|report} [--data DIR] [--out DIR] [--only KEYS]"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .experiments import ROOT, holdout, load_design, save_holdout, train


def main():
    p = argparse.ArgumentParser(prog="bands")
    p.add_argument("step", choices=["train", "holdout", "report"])
    p.add_argument("--data", default=str(ROOT / "data" / "clean"))
    p.add_argument("--out", default=str(ROOT / "results"))
    p.add_argument("--only", default="")
    a = p.parse_args()
    cfg = load_design()
    keys = [k for k in cfg["tests"] if not a.only or k in a.only.split(",")]
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    if a.step == "train":
        chosen = {}
        for k in keys:
            if not (data / cfg["tests"][k]["file"]).exists():
                print(f"{k}: no data, skipped"); continue
            chosen[k] = train(cfg, k, data)
            c = chosen[k]
            print(f"{k}: train {c['train']} chosen {c['chosen']} fixed {c['fixed_delta0']} "
                  f"Sharpe {c['train_sharpe_chosen']:.3f} DSR {c['deflated_sharpe_train']:.3f}")
        (out / "chosen.json").write_text(json.dumps(chosen, indent=2))

    elif a.step == "holdout":
        frozen = ROOT / "configs" / "chosen.json"
        if not frozen.exists():
            raise SystemExit("configs/chosen.json is missing: commit the training choice and tag "
                             "design-frozen before running the holdout.")
        chosen = json.loads(frozen.read_text())
        for k in keys:
            if k not in chosen:
                print(f"{k}: not trained, skipped"); continue
            res = holdout(cfg, k, data, chosen[k])
            save_holdout(res, out / k)
            t = res["table"]
            print(k, res["window"])
            print(t[["cagr", "vol", "sharpe", "max_dd", "turnover", "tax_pa", "avg_weight"]].round(4))

    elif a.step == "report":
        from .report import build
        build(cfg, out)


if __name__ == "__main__":
    main()
