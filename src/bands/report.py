"""Build the paper's tables (LaTeX), figures (PDF) and number macros from the
holdout results. Nothing in the paper is typed by hand."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

RULES = [("state_band", "State-dependent band"), ("strategic_rebalancing", "Strategic Rebalancing"),
         ("fixed_band", "Fixed band"), ("monthly", "Monthly"), ("quarterly", "Quarterly"),
         ("buy_and_hold", "Buy and hold")]
MACRO = {"A": "A", "B": "B", "C1": "CSPY", "C2": "CEFA", "C3": "CEEM", "C4": "CGLD", "D": "D", "E": "E", "F": "F"}
UNTAXED, TAXED, ETFS = ["A", "B", "C1", "C2", "C3", "C4"], ["D", "E", "F"], ["C1", "C2", "C3", "C4"]


def pct(x, d=1):
    return "--" if pd.isna(x) else f"{100 * x:.{d}f}"


def num(x, d=2):
    return "--" if pd.isna(x) else f"{x:.{d}f}"


def pval(p):
    return "--" if p is None or pd.isna(p) else ("<0.01" if p < 0.01 else f"{p:.2f}")


def load(out: Path, cfg):
    res = {}
    for k in cfg["tests"]:
        d = out / "holdout" / k
        if not (d / "table.csv").exists():
            continue
        r = {n: pd.read_csv(d / f, index_col=0) for n, f in
             [("table", "table.csv"), ("decomp", "decomp.csv"), ("heat_a", "heat_a.csv"),
              ("heat_b", "heat_b.csv"), ("monthly", "monthly.csv")]}
        r["regimes"] = pd.read_csv(d / "regimes.csv")
        r["worst_dd"] = pd.read_csv(d / "worst_dd.csv")
        for f in d.glob("robust_*.csv"):
            r[f.stem] = pd.read_csv(f, index_col=0)
        r.update(json.loads((d / "summary.json").read_text()))
        res[k] = r
    return res


def write(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def tab_main(res, cfg, keys, caption, label):
    lines = [r"\begin{table}[t]\centering\small", rf"\caption{{{caption}}}\label{{{label}}}",
             r"\begin{tabular}{llrrrrrr}\toprule",
             r"Test & Rule & Return & Vol. & Sharpe & Max DD & Turnover & Costs+tax \\",
             r" & & \% p.a. & \% p.a. & & \% & \% p.a. & bp p.a. \\ \midrule"]
    for k in keys:
        if k not in res:
            continue
        t = res[k]["table"]
        name = cfg["tests"][k]["name"].replace("&", r"\&")
        first = True
        for rid, rname in RULES:
            if rid not in t.index:
                continue
            row = t.loc[rid]
            cell = rf"\multirow{{6}}{{*}}{{\parbox{{2.3cm}}{{{k}: {name}\\ \scriptsize {res[k]['window'][0][:4]}--{res[k]['window'][1][:4]}}}}}" if first else ""
            bold = (lambda s: rf"\textbf{{{s}}}") if rid == "state_band" else (lambda s: s)
            lines.append(f"{cell} & {bold(rname)} & {pct(row.cagr)} & {pct(row.vol)} & {num(row.sharpe)} & "
                         f"{pct(row.max_dd)} & {pct(row.turnover, 0)} & {10000 * (row.cost_pa + row.tax_pa):.0f} \\\\")
            first = False
        lines.append(r"\midrule" if k != keys[-1] else r"\bottomrule")
    lines += [r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def tab_summary(res, cfg, chosen):
    lines = [r"\begin{table}[t]\centering\small",
             r"\caption{Holdout summary. Sharpe ratios of the state-dependent band (SDB), Strategic Rebalancing (SR) "
             r"and the fixed band (FB); the difference to SR with its HAC $p$-value; the difference in maximum drawdown "
             r"to SR (positive = shallower) with its bootstrap $p$-value; and the parameters chosen on training years.}"
             r"\label{tab:summary}",
             r"\begin{tabular}{lrrrrrrrl}\toprule",
             r"Test & SDB & SR & FB & SDB$-$SR & $p$ & $\Delta$MaxDD & $p$ & $\delta_0,a,b,c$ \\ \midrule"]
    for k in UNTAXED + TAXED:
        if k not in res:
            continue
        t = res[k]["table"]; ts = res[k]["tests"]
        d, p = ts["sharpe_vs_sr"]
        bo = ts["boot_vs_sr"]
        ch = chosen[k]["chosen"]
        par = f"{100*ch['delta0']:.1f}, {100*ch['a']:.1f}, {100*ch['b']:.0f}, {ch['c']:.0f}"
        lines.append(f"{k} & {num(t.loc['state_band','sharpe'])} & {num(t.loc['strategic_rebalancing','sharpe'])} & "
                     f"{num(t.loc['fixed_band','sharpe'])} & {num(d)} & {pval(p)} & {pct(bo['dd_diff'])} & "
                     f"{pval(bo['dd_p'])} & {par} \\\\")
        if k == "C4":
            lines.append(r"\midrule")
    lines += [r"\bottomrule\end{tabular}",
              r"\par\smallskip\footnotesize $\delta_0$, $a$, $b$ in percentage points; $c$ multiplies the cost of buying.",
              r"\end{table}"]
    return "\n".join(lines)


def tab_decomp(res, cfg):
    lines = [r"\begin{table}[t]\centering\small",
             r"\caption{Where the return comes from (holdout, bp per year). Each rule's mean return over a cost-free "
             r"monthly rebalance to 60\% splits exactly into level + timing $-$ costs $-$ taxes. The last column bridges "
             r"to the difference in compound annual return.}\label{tab:decomp}",
             r"\begin{tabular}{llrrrrrr}\toprule",
             r"Test & Rule & Level & Timing & Costs & Taxes & Total & Compound \\ \midrule"]
    for k in UNTAXED + TAXED:
        if k not in res:
            continue
        d = res[k]["decomp"]
        for rid, rname in RULES[:3]:
            r = d.loc[rid]
            lab = k if rid == "state_band" else ""
            lines.append(f"{lab} & {rname} & {1e4*r.level:.0f} & {1e4*r.timing:.0f} & {1e4*r.costs:.0f} & "
                         f"{1e4*r.taxes:.0f} & {1e4*r.arith_total:.0f} & {1e4*r.cagr_gap:.0f} \\\\")
        lines.append(r"\addlinespace")
    lines += [r"\bottomrule\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def tab_regimes(res, keys):
    lines = [r"\begin{table}[t]\centering\small",
             r"\caption{When the band wins. Average monthly return of the state-dependent band minus Strategic "
             r"Rebalancing (bp), by the trend and choppiness signals known at the start of the month; months in "
             r"brackets. Choppy = choppiness score at or above its holdout median.}\label{tab:regimes}",
             r"\begin{tabular}{lrrrr}\toprule",
             r"Test & Up, choppy & Up, persistent & Down, choppy & Down, persistent \\ \midrule"]
    for k in keys:
        if k not in res:
            continue
        g = res[k]["regimes"].set_index(["trend", "moves"])
        cells = []
        for tr, mv in [("up", "choppy"), ("up", "persistent"), ("down", "choppy"), ("down", "persistent")]:
            v = g.loc[(tr, mv)]
            cells.append(f"{1e4*v.gain_vs_sr_pm:.1f} ({int(v.months)})" if v.months else "--")
        lines.append(f"{k} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def tab_robust(res, chosen):
    lines = [r"\begin{table}[t]\centering\small",
             r"\caption{Robustness (holdout Sharpe ratios). Double costs: non-tax costs doubled. Same risk: each rule's "
             r"target shifted so its average stock weight equals the benchmark's. Mid-month: checks on the first trading "
             r"day on or after the 15th. DSR: deflated Sharpe ratio of the chosen version on training years, "
             r"for 144 versions tried.}\label{tab:robust}",
             r"\begin{tabular}{lrrrrrrr}\toprule",
             r" & \multicolumn{2}{c}{Double costs} & \multicolumn{2}{c}{Same risk} & \multicolumn{2}{c}{Mid-month} & \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
             r"Test & SDB & SR & SDB & SR & SDB & SR & DSR \\ \midrule"]
    for k in UNTAXED + TAXED:
        if k not in res:
            continue
        r = res[k]
        g = lambda n, rule: num(r[n].loc[rule, "sharpe"]) if n in r else "--"  # noqa: E731
        lines.append(f"{k} & {g('robust_double_costs','state_band')} & {g('robust_double_costs','strategic_rebalancing')} & "
                     f"{g('robust_same_risk','state_band')} & {g('robust_same_risk','strategic_rebalancing')} & "
                     f"{g('robust_mid_month','state_band')} & {g('robust_mid_month','strategic_rebalancing')} & "
                     f"{num(chosen[k]['deflated_sharpe_train'])} \\\\")
    lines += [r"\bottomrule\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def tab_worst(res, k="A"):
    if k not in res:
        return ""
    w = res[k]["worst_dd"]
    lines = [r"\begin{table}[t]\centering\small",
             rf"\caption{{Test {k}: return of each rule over the five deepest drawdowns of the monthly-rebalanced "
             r"benchmark in the holdout, peak to trough (\%).}\label{tab:worst}",
             r"\begin{tabular}{lrrrrr}\toprule",
             r"Peak to trough & Benchmark & SDB & SR & Fixed band & Monthly \\ \midrule"]
    for _, r in w.iterrows():
        lines.append(f"{r.peak[:7]} to {r.trough[:7]} & {pct(r.benchmark)} & {pct(r.state_band)} & "
                     f"{pct(r.strategic_rebalancing)} & {pct(r.fixed_band)} & {pct(r.monthly)} \\\\")
    lines += [r"\bottomrule\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def fig_heat(res, k, out: Path):
    if k not in res:
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), constrained_layout=True)
    vals = np.concatenate([res[k]["heat_a"].values.ravel(), res[k]["heat_b"].values.ravel()])
    lim = max(0.05, np.nanmax(np.abs(vals)))
    for ax, key, ylab in [(axes[0], "heat_a", "trend widening $a$"), (axes[1], "heat_b", "choppiness narrowing $b$")]:
        h = res[k][key]
        im = ax.imshow(h.values, cmap="RdBu", vmin=-lim, vmax=lim, origin="lower", aspect="auto")
        ax.set_xticks(range(h.shape[1]), [f"{100*float(c):.1f}" for c in h.columns])
        ax.set_yticks(range(h.shape[0]), [f"{100*float(i):.1f}" for i in h.index])
        ax.set_xlabel(r"base half-width $\delta_0$ (%)"); ax.set_ylabel(ylab + " (%)")
        for i in range(h.shape[0]):
            for j in range(h.shape[1]):
                ax.text(j, i, f"{h.values[i, j]:+.2f}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=axes, shrink=0.85, label="Sharpe minus SR")
    fig.savefig(out / f"heat_{k}.pdf"); plt.close(fig)


def fig_wealth(res, k, out: Path):
    if k not in res:
        return
    m = res[k]["monthly"]
    m.index = pd.PeriodIndex(m.index, freq="M").to_timestamp()
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 4.4), sharex=True, constrained_layout=True,
                             gridspec_kw={"height_ratios": [2, 1]})
    style = {"state_band": ("State-dependent band", "#1f5fa8", 1.6), "strategic_rebalancing": ("Strategic Rebalancing", "#c0582b", 1.2),
             "monthly": ("Monthly", "#777777", 1.0)}
    for c, (lab, col, lw) in style.items():
        w = (1 + m[c]).cumprod()
        axes[0].plot(w.index, w, label=lab, color=col, lw=lw)
        axes[1].plot(w.index, w / w.cummax() - 1, color=col, lw=lw)
    axes[0].set_yscale("log"); axes[0].set_ylabel("Growth of 1 (log)")
    axes[0].legend(frameon=False, fontsize=8); axes[1].set_ylabel("Drawdown")
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
    fig.savefig(out / f"wealth_{k}.pdf"); plt.close(fig)


def macros(res, chosen, cfg) -> str:
    out = ["% generated by python -m bands report; do not edit"]

    def m(name, val):
        out.append(rf"\newcommand{{\{name}}}{{{val}}}")
    for k, r in res.items():
        p = MACRO[k]
        t = r["table"]
        for rid, short in [("state_band", "SDB"), ("strategic_rebalancing", "SR"), ("fixed_band", "FB"),
                           ("monthly", "Mon"), ("buy_and_hold", "BH")]:
            m(f"{p}{short}Sharpe", num(t.loc[rid, "sharpe"]))
            m(f"{p}{short}Ret", pct(t.loc[rid, "cagr"]))
            m(f"{p}{short}DD", pct(-t.loc[rid, "max_dd"]))
            m(f"{p}{short}Turn", pct(t.loc[rid, "turnover"], 0))
            m(f"{p}{short}Weight", pct(t.loc[rid, "avg_weight"], 0))
        d, pv = r["tests"]["sharpe_vs_sr"]
        m(f"{p}DiffSR", num(d)); m(f"{p}PSR", pval(pv))
        d2, pv2 = r["tests"]["sharpe_vs_fixed"]
        m(f"{p}DiffFB", num(d2)); m(f"{p}PFB", pval(pv2))
        m(f"{p}DDdiff", pct(r["tests"]["boot_vs_sr"]["dd_diff"]))
        m(f"{p}Start", r["window"][0][:4]); m(f"{p}End", r["window"][1][:4])
        m(f"{p}EndDate", r["window"][1])
        for rid, short in [("strategic_rebalancing", "SR"), ("fixed_band", "FB"), ("monthly", "Mon")]:
            dd_ = r["decomp"].loc[rid]
            for part in ["level", "timing", "taxes", "costs"]:
                v = abs(dd_[part]) if part in ("taxes", "costs") else dd_[part]
                m(f"{p}{short}Dec{part.capitalize()}", f"{1e4*v:.1f}")
        dc = r["decomp"].loc["state_band"]
        for part in ["level", "timing", "costs", "taxes"]:
            m(f"{p}Dec{part.capitalize()}", f"{1e4*dc[part]:.0f}")
        pr = r["predictability"]
        m(f"{p}Trades", pr["our_trades"])
        m(f"{p}SameCrowd", pct(pr["share_same_as_crowd_2pct"], 0))
        c = chosen[k]
        m(f"{p}TrainStart", c["train"][0][:4]); m(f"{p}TrainEnd", c["train"][1][:4])
        m(f"{p}DSR", num(c["deflated_sharpe_train"]))
        m(f"{p}ChDelta", f"{100*c['chosen']['delta0']:.1f}"); m(f"{p}ChA", f"{100*c['chosen']['a']:.1f}")
        m(f"{p}ChB", f"{100*c['chosen']['b']:.0f}"); m(f"{p}ChC", f"{c['chosen']['c']:.0f}")
        m(f"{p}FixedDelta", f"{100*c['fixed_delta0']:.1f}")
    uk = Path(__file__).resolve().parents[2] / "results" / "holdout_ukcash" / "E" / "table.csv"
    if uk.exists():
        u = pd.read_csv(uk, index_col=0)
        for rid, short in [("state_band", "SDB"), ("strategic_rebalancing", "SR"), ("fixed_band", "FB")]:
            m(f"ECash{short}Sharpe", num(u.loc[rid, "sharpe"]))
    # cross-test aggregates for the main claim
    gain_fb = {k: res[k]["table"].loc["state_band", "sharpe"] - res[k]["table"].loc["fixed_band", "sharpe"] for k in res}
    gain_sr = {k: res[k]["table"].loc["state_band", "sharpe"] - res[k]["table"].loc["strategic_rebalancing", "sharpe"] for k in res}
    tx = [gain_fb[k] for k in TAXED if k in gain_fb]; et = [gain_fb[k] for k in ETFS if k in gain_fb]
    m("GainFBTaxed", num(np.mean(tx)) if tx else "--"); m("GainFBETF", num(np.mean(et)) if et else "--")
    m("NBeatSR", sum(v > 0 for v in gain_sr.values())); m("NTests", len(gain_sr))
    m("NBeatFB", sum(v > 0 for v in gain_fb.values()))
    return "\n".join(out) + "\n"


def tab_data(cfg, chosen, root: Path):
    rep = json.loads((root / "data" / "report.json").read_text()) if (root / "data" / "report.json").exists() else {}
    files = rep.get("files", {})
    lines = [r"\begin{table}[t]\centering\small",
             r"\caption{Test beds. Costs are per unit traded, one way; purchase taxes apply to buys only. "
             r"Training and holdout years after a three-year warm-up for the signals.}\label{tab:data}",
             r"\begin{tabular}{llllll}\toprule",
             r"Test & Risky / safe sleeve & Training & Holdout & Cost & Purchase tax \\ \midrule"]
    sleeves = {"A": "US market / 10-yr Treasury", "B": "US market / T-bills", "C1": "SPY / BIL", "C2": "EFA / BIL",
               "C3": "EEM / BIL", "C4": "GLD / BIL", "D": "Satrix 40 (JSE Top 40) / ZAR 3m",
               "E": "iShares FTSE 100 / GBP 3m", "F": "CAC 40 fund / EUR 3m"}
    for k, t in cfg["tests"].items():
        if k not in chosen:
            continue
        c = chosen[k]
        tax = ", ".join(f"{100*r:.2g}\\% from {d[:4]}" if len(t["tax"]) > 1 else f"{100*r:.2g}\\%"
                        for d, r in t["tax"]) or "none"
        lines.append(f"{k} & {sleeves[k]} & {c['train'][0][:7]} to {c['train'][1][:7]} & "
                     f"{c['holdout'][0][:7]} to {c['holdout'][1][:7]} & {100*t['buy_cost']:.2f}\\% & {tax} \\\\")
    lines += [r"\bottomrule\end{tabular}", r"\end{table}"]
    return "\n".join(lines)


def tab_sources(root: Path):
    rep = json.loads((root / "data" / "report.json").read_text())
    esc = lambda x: str(x).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&").replace("^", r"\^{}")  # noqa: E731
    lines = [r"\begin{table}[h]\centering\footnotesize",
             r"\caption{Data files built by \texttt{data/fetch.py}, with the first 12 characters of each file's SHA-256.}"
             r"\label{tab:sources}",
             r"\begin{tabular}{p{1.6cm}p{2.1cm}p{8.6cm}l}\toprule File & Dates & Source & SHA-256 \\ \midrule"]
    for f, v in rep.get("files", {}).items():
        lines.append(f"{esc(f)} & {v['first'][:7]} to {v['last'][:7]} & {esc(v["note"].replace("from FRED Yahoo", "from Yahoo"))} & "
                     f"\\texttt{{{rep.get('sha256', {}).get(f, '')[:12]}}} \\\\")
    cl = rep.get("cleaning", {})
    lines += [r"\bottomrule\end{tabular}",
              r"\par\smallskip Prices replaced as isolated bad ticks: " +
              (", ".join(f"{esc(k)} {v}" for k, v in cl.items()) or "none") + ".",
              r"\end{table}"]
    return "\n".join(lines)


def build(cfg, out: Path):
    out = Path(out)
    chosen = json.loads((Path(__file__).resolve().parents[2] / "configs" / "chosen.json").read_text())
    res = load(out, cfg)
    tdir, fdir = out / "tables", out / "figures"
    fdir.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[2]
    if (root / "data" / "report.json").exists():
        write(tdir / "sources.tex", tab_sources(root))
    write(tdir / "data.tex", tab_data(cfg, chosen, Path(__file__).resolve().parents[2]))
    write(tdir / "main_untaxed.tex", tab_main(res, cfg, [k for k in UNTAXED if k in res],
          "Untaxed tests, holdout years. Net of trading costs.", "tab:untaxed"))
    write(tdir / "main_taxed.tex", tab_main(res, cfg, [k for k in TAXED if k in res],
          "Markets that tax share purchases, holdout years. Net of trading costs and purchase tax.", "tab:taxed"))
    write(tdir / "summary.tex", tab_summary(res, cfg, chosen))
    write(tdir / "decomp.tex", tab_decomp(res, cfg))
    write(tdir / "regimes.tex", tab_regimes(res, [k for k in UNTAXED + TAXED if k in res]))
    write(tdir / "robust.tex", tab_robust(res, chosen))
    write(tdir / "worst.tex", tab_worst(res))
    write(out / "numbers.tex", macros(res, chosen, cfg))
    for k in ["A", "B", "D", "E"]:
        fig_heat(res, k, fdir)
    for k in ["A", "B"]:
        fig_wealth(res, k, fdir)
    print(f"report: {len(res)} tests -> {tdir}, {fdir}")
