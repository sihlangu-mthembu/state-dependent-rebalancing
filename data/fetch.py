"""Download every series the paper uses and write data/clean/<test>.csv with
columns risky, safe, rf (daily simple returns). Nothing downloaded is committed;
data/report.json records what was used. Run: python data/fetch.py"""
from __future__ import annotations

import io
import json
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
RAW, CLEAN = HERE / "raw", HERE / "clean"
UA = {"User-Agent": "Mozilla/5.0 (research script; state-dependent-rebalancing)"}
REPORT: dict = {}


def get(url, tries=4, timeout=(15, 60)):
    for k in range(tries):
        try:
            print(f"  GET {url}", flush=True)
            r = requests.get(url, headers=UA, timeout=timeout)
            if r.status_code == 200 and r.content:
                return r.content
            print(f"  {url} -> HTTP {r.status_code}")
        except Exception as e:  # network hiccup
            print(f"  {url} -> {e}")
        time.sleep(3 * (k + 1))
    raise RuntimeError(f"failed: {url}")


# ---- sources -----------------------------------------------------------------

def french_daily() -> pd.DataFrame:
    url = ("https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
           "F-F_Research_Data_Factors_daily_CSV.zip")
    z = zipfile.ZipFile(io.BytesIO(get(url)))
    text = z.read(z.namelist()[0]).decode("latin-1")
    rows = []
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 5 and parts[0].isdigit() and len(parts[0]) == 8:
            rows.append(parts[:5])
    df = pd.DataFrame(rows, columns=["date", "mkt_rf", "smb", "hml", "rf"])
    df.index = pd.to_datetime(df.pop("date"), format="%Y%m%d")
    df = df.astype(float) / 100.0
    REPORT["ken_french_daily"] = {"url": url, "first": str(df.index[0].date()), "last": str(df.index[-1].date())}
    return df


def fred(series: list[str]) -> tuple[pd.Series, str]:
    last_err = None
    for s in series:
        try:
            raw = get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={s}", tries=1, timeout=(5, 20))
            df = pd.read_csv(io.BytesIO(raw))
            df.columns = ["date", "value"]
            df["date"] = pd.to_datetime(df["date"])
            v = pd.to_numeric(df["value"], errors="coerce")
            out = pd.Series(v.values, index=df["date"]).dropna()
            if len(out) > 24:
                REPORT[f"fred_{s}"] = {"first": str(out.index[0].date()), "last": str(out.index[-1].date())}
                return out, s
        except Exception as e:
            last_err = e
    raise RuntimeError(f"no FRED series worked: {series}: {last_err}")


def dbnomics(series_ids: list[str]) -> tuple[pd.Series, str]:
    """Monthly series mirrored by DBnomics (IMF, OECD), no key needed."""
    last_err = None
    for sid in series_ids:
        try:
            raw = get(f"https://api.db.nomics.world/v22/series/{sid}?observations=1&format=json", tries=2)
            doc = json.loads(raw)["series"]["docs"][0]
            s = pd.Series(pd.to_numeric(pd.Series(doc["value"]), errors="coerce").values,
                          index=pd.PeriodIndex(doc["period"], freq="M").to_timestamp()).dropna()
            if len(s) > 24:
                REPORT[f"dbnomics_{sid}"] = {"first": str(s.index[0].date()), "last": str(s.index[-1].date())}
                return s, f"DBnomics {sid}"
        except Exception as e:
            last_err = e
            print(f"  dbnomics {sid}: {e}")
    raise RuntimeError(f"no DBnomics series worked: {series_ids}: {last_err}")


def ecb_euribor3m() -> tuple[pd.Series, str]:
    url = ("https://data-api.ecb.europa.eu/service/data/FM/M.U2.EUR.RT.MM.EURIBOR3MD_.HSTA"
           "?format=csvdata")
    df = pd.read_csv(io.BytesIO(get(url, tries=2)))
    s = pd.Series(df["OBS_VALUE"].values, index=pd.PeriodIndex(df["TIME_PERIOD"], freq="M").to_timestamp()).dropna()
    REPORT["ecb_euribor3m"] = {"first": str(s.index[0].date()), "last": str(s.index[-1].date())}
    return s, "ECB Euribor 3-month"


def short_rate(fred_ids, dbn_ids, ecb=False) -> tuple[pd.Series, str]:
    """Try FRED, then DBnomics, then (euro) the ECB."""
    tries = [lambda: fred(fred_ids)]
    if ecb:
        tries.append(ecb_euribor3m)
    tries.append(lambda: dbnomics(dbn_ids))
    err = None
    for f in tries:
        try:
            return f()
        except Exception as e:
            err = e
    raise RuntimeError(f"no short-rate source worked: {err}")


def yahoo(tickers: list[str], start="1990-01-01") -> tuple[pd.Series, str]:
    import yfinance as yf
    for t in tickers:
        for k in range(3):
            try:
                print(f"  yahoo {t} try {k + 1}", flush=True)
                df = yf.download(t, start=start, auto_adjust=True, progress=False, threads=False)
                if df is not None and len(df) > 500:
                    s = df["Close"]
                    if isinstance(s, pd.DataFrame):
                        s = s.iloc[:, 0]
                    s = s.dropna()
                    REPORT[f"yahoo_{t}"] = {"first": str(s.index[0].date()), "last": str(s.index[-1].date()),
                                            "adjusted": True}
                    return s, t
            except Exception as e:
                print(f"  yahoo {t}: {e}")
            time.sleep(5 * (k + 1))
    raise RuntimeError(f"no Yahoo ticker worked: {tickers}")


def stooq(symbol: str) -> pd.Series:
    raw = get(f"https://stooq.com/q/d/l/?s={symbol}&i=d")
    df = pd.read_csv(io.BytesIO(raw))
    s = pd.Series(df["Close"].values, index=pd.to_datetime(df["Date"])).dropna()
    REPORT[f"stooq_{symbol}"] = {"first": str(s.index[0].date()), "last": str(s.index[-1].date())}
    return s


def price(yahoo_tickers, stooq_symbol=None) -> tuple[pd.Series, str]:
    try:
        return yahoo(yahoo_tickers)
    except Exception as e:
        if not stooq_symbol:
            raise
        print(f"  falling back to Stooq for {yahoo_tickers}: {e}")
        return stooq(stooq_symbol), f"stooq:{stooq_symbol}"


# ---- cleaning ----------------------------------------------------------------

def clean_prices(p: pd.Series, name: str) -> pd.Series:
    """Remove isolated bad ticks: a price more than 30% away from its 21-day
    rolling median is treated as missing and carried forward."""
    med = p.rolling(21, center=True, min_periods=5).median()
    bad = (p / med - 1).abs() > 0.30
    REPORT.setdefault("cleaning", {})[name] = int(bad.sum())
    return p.mask(bad).ffill()


def to_returns(p: pd.Series) -> pd.Series:
    return p.pct_change().dropna()


def bond_returns(yield_pct: pd.Series) -> pd.Series:
    """Daily return of a constant-maturity 10-year par bond from its yield:
    yesterday's par bond repriced at today's yield, plus accrued coupon."""
    y = yield_pct / 100.0
    y0, y1 = y.shift(1), y
    dt = y.index.to_series().diff().dt.days / 365.0
    n, h = 20, 2.0
    disc = (1 + y1 / h) ** (-n)
    price = (y0 / h) * (1 - disc) / (y1 / h) + disc
    r = price - 1 + y0 * dt
    return r.dropna()


def rate_daily(annual_pct: pd.Series, dates: pd.DatetimeIndex) -> pd.Series:
    """Monthly annualised rate in % -> daily simple return on each trading day."""
    m = annual_pct.copy()
    m.index = m.index.to_period("M")
    m = m[~m.index.duplicated()]
    per = dates.to_period("M")
    vals = m.reindex(pd.period_range(min(m.index.min(), per.min()), per.max(), freq="M")).ffill().bfill()
    r = vals.reindex(per).to_numpy() / 100.0
    return pd.Series((1 + r) ** (1 / 252) - 1, index=dates)


def write(name: str, risky: pd.Series, safe: pd.Series, rf: pd.Series, note: str):
    df = pd.concat({"risky": risky, "safe": safe, "rf": rf}, axis=1).dropna()
    df.index.name = "date"
    CLEAN.mkdir(parents=True, exist_ok=True)
    df.to_csv(CLEAN / name, float_format="%.8g")
    REPORT.setdefault("files", {})[name] = {"first": str(df.index[0].date()), "last": str(df.index[-1].date()),
                                            "days": len(df), "note": note}
    print(f"wrote {name}: {df.index[0].date()} to {df.index[-1].date()}, {len(df)} days")


# ---- builds ------------------------------------------------------------------

def build_us():
    ff = french_daily()
    try:
        y10, sid = fred(["DGS10"])
    except Exception:
        y10, t = yahoo(["^TNX"], start="1962-01-01")
        if y10.median() > 20:          # quoted in tenths of a percent in some periods
            y10 = y10 / 10.0
        sid = f"Yahoo {t} (CBOE 10-year yield)"
    y10 = y10.reindex(ff.index).ffill().dropna()
    bond = bond_returns(y10)
    mkt = ff["mkt_rf"] + ff["rf"]
    write("us_6040.csv", mkt, bond, ff["rf"], f"Ken French market; 10-year par bond from FRED {sid}")
    write("us_demon.csv", mkt, ff["rf"], ff["rf"], "Ken French market and one-month T-bill")


def build_etfs():
    bil, src_b = price(["BIL"], "bil.us")
    rb = to_returns(clean_prices(bil, "BIL"))
    for t, f in [("SPY", "etf_spy.csv"), ("EFA", "etf_efa.csv"), ("EEM", "etf_eem.csv"), ("GLD", "etf_gld.csv")]:
        try:
            p, src = price([t], f"{t.lower()}.us")
            r = to_returns(clean_prices(p, t))
            idx = r.index.intersection(rb.index)
            write(f, r[idx], rb[idx], rb[idx], f"{src} against {src_b}, adjusted closes")
        except Exception as e:
            REPORT.setdefault("failed", {})[f] = str(e)
            print(f"FAILED {f}: {e}")


def build_taxed():
    specs = [
        ("za.csv", ["STX40.JO"], ["IR3TIB01ZAM156N"], ["IMF/IFS/M.ZA.FITB_PA", "OECD/MEI/ZAF.IR3TIB01.ST.M"],
         False, "Satrix 40 (JSE Top 40)"),
        ("uk.csv", ["ISF.L", "^FTSE"], ["IR3TIB01GBM156N"], ["IMF/IFS/M.GB.FITB_PA", "OECD/MEI/GBR.IR3TIB01.ST.M"],
         False, "iShares Core FTSE 100"),
        ("fr.csv", ["CAC.PA", "C40.PA", "^FCHI"], ["IR3TIB01EZM156N"], ["IMF/IFS/M.U2.FIMM_PA"],
         True, "CAC 40 tracker"),
    ]
    for f, tickers, rates, dbn, ecb, label in specs:
        try:
            p, src = yahoo(tickers, start="1995-01-01")
            r = to_returns(clean_prices(p, src))
            rate, rid = short_rate(rates, dbn, ecb)
            cash = rate_daily(rate, r.index)
            write(f, r, cash, cash, f"{label} via Yahoo {src} (adjusted); cash from {rid}, "
                                    f"rate data to {rate.index[-1].date()}, carried forward after")
        except Exception as e:
            REPORT.setdefault("failed", {})[f] = str(e)
            print(f"FAILED {f}: {e}")


def build_tourney():
    """Data for the strategy tournament (configs/tournament.yaml)."""
    ff = french_daily()
    url = ("https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
           "F-F_Momentum_Factor_daily_CSV.zip")
    z = zipfile.ZipFile(io.BytesIO(get(url)))
    text = z.read(z.namelist()[0]).decode("latin-1")
    rows = [[p.strip() for p in line.split(",")][:2] for line in text.splitlines()
            if line.split(",")[0].strip().isdigit() and len(line.split(",")[0].strip()) == 8]
    umd = pd.Series([float(r[1]) / 100 for r in rows], index=pd.to_datetime([r[0] for r in rows], format="%Y%m%d"))
    REPORT["ken_french_umd_daily"] = {"first": str(umd.index[0].date()), "last": str(umd.index[-1].date())}
    out = pd.DataFrame({"mkt": ff["mkt_rf"] + ff["rf"], "rf": ff["rf"], "umd": umd}).dropna()
    out.index.name = "date"
    CLEAN.mkdir(parents=True, exist_ok=True)
    out.to_csv(CLEAN / "t_ff.csv", float_format="%.8g")
    REPORT.setdefault("files", {})["t_ff.csv"] = {"first": str(out.index[0].date()), "last": str(out.index[-1].date()),
                                                  "days": len(out), "note": "Ken French market, T-bill, momentum (UMD)"}
    prices = {}
    for t in ["SPY", "TLT", "IEF", "EFA", "EEM", "GLD", "DBC", "VNQ", "BIL", "BTC-USD"]:
        p, src = yahoo([t], start="1993-01-01")
        prices[t] = clean_prices(p, t)
    px = pd.DataFrame(prices)
    px.index = pd.to_datetime(px.index).tz_localize(None).normalize()
    px = px[~px.index.duplicated()]
    # US trading days only (BTC trades every day; its weekend moves accrue to the next trading day)
    days = px["SPY"].dropna().index
    px = px.reindex(px.index.union(days)).ffill().reindex(days)
    rets = px.pct_change().iloc[1:]
    rets.index.name = "date"
    rets.to_csv(CLEAN / "t_etf.csv", float_format="%.8g")
    REPORT["files"]["t_etf.csv"] = {"first": str(rets.index[0].date()), "last": str(rets.index[-1].date()),
                                    "days": len(rets), "note": "Yahoo adjusted closes; first valid date per column varies"}
    print("wrote t_ff.csv and t_etf.csv")


def build_uk_cashfix():
    """Robustness for test E: the IMF UK T-bill series stops in Aug 2016. Splice it with the
    daily return of a sterling ultrashort bond fund (iShares ERNS.L) from then on."""
    global CLEAN
    p, src = yahoo(["ISF.L", "^FTSE"], start="1995-01-01")
    r = to_returns(clean_prices(p, src))
    rate, rid = short_rate(["IR3TIB01GBM156N"], ["IMF/IFS/M.GB.FITB_PA"])
    cash = rate_daily(rate, r.index)
    e, esrc = yahoo(["ERNS.L"], start="2013-01-01")
    er = to_returns(clean_prices(e, esrc)).reindex(r.index).fillna(0.0)
    cut = rate.index[-1] + pd.offsets.MonthEnd(0)
    cash = cash.where(r.index <= cut, er)
    CLEAN = HERE / "alt"
    write("uk.csv", r, cash, cash, f"iShares Core FTSE 100 via Yahoo {src}; cash from {rid} to "
                                   f"{rate.index[-1].date()}, then {esrc} daily returns")


if __name__ == "__main__":
    import sys
    if (HERE / "report.json").exists():
        REPORT.update(json.loads((HERE / "report.json").read_text()))
    parts = sys.argv[1:] or ["us", "etfs", "taxed"]
    for part in parts:
        try:
            {"us": build_us, "etfs": build_etfs, "taxed": build_taxed, "uk_cashfix": build_uk_cashfix,
             "tourney": build_tourney}[part]()
        except Exception as e:
            REPORT.setdefault("failed", {})[part] = str(e)
            print(f"FAILED {part}: {e}")
    (HERE / "report.json").write_text(json.dumps(REPORT, indent=2))
    print(json.dumps(REPORT.get("failed", {}), indent=2))
