"""Daily price history with an on-disk cache.

Sources
-------
``yahoo``  Yahoo Finance daily bars: the ``yfinance`` package when installed,
           otherwise Yahoo's chart endpoint directly. Free, no key, unofficial.
``csv``    Your own files (for example a CRSP/WRDS or Bloomberg export), one
           ``<TICKER>.csv`` per name with columns date, adj_close[, close, volume,
           split]; ``close`` is the price as traded, ``split`` the split ratio
           on the day a split took effect (2 for 2-for-1; 1 or blank otherwise).

Returns use *adjusted* closes (splits and dividends). Yahoo's ``close`` is
adjusted for splits too (not for dividends), so the split events are kept as
well: ``split`` is the ratio on each day a split took effect, 1 otherwise.
Market capitalisation uses them to match share counts, which filings report
as they stood, to the close (see `DataStore.market_caps`).
"""
from __future__ import annotations

import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

from ..fileio import write_atomic
from .edgar import DataUnavailable

CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
COLUMNS = ["close", "adj_close", "volume", "split"]


def _utc_day(t: int) -> pd.Timestamp:
    return pd.Timestamp(datetime.fromtimestamp(t, tz=timezone.utc).date())


def parse_yahoo_chart(payload: dict) -> pd.DataFrame:
    """Turn a Yahoo chart-API response into a (date-indexed) frame."""
    chart = payload.get("chart", {})
    if chart.get("error") or not chart.get("result"):
        raise DataUnavailable(f"Yahoo returned no data: {chart.get('error')}")
    res = chart["result"][0]
    ts = res.get("timestamp") or []
    quote = res["indicators"]["quote"][0]
    adj = (res["indicators"].get("adjclose") or [{}])[0].get("adjclose") or quote["close"]
    idx = pd.DatetimeIndex([_utc_day(t) for t in ts])
    df = pd.DataFrame({"close": quote["close"], "adj_close": adj, "volume": quote["volume"], "split": 1.0}, index=idx)
    df = df.dropna(subset=["close", "adj_close"])
    for ev in ((res.get("events") or {}).get("splits") or {}).values():
        day, ratio = _utc_day(ev["date"]), float(ev["numerator"]) / float(ev["denominator"])
        pos = df.index.searchsorted(day)  # the trading day the split took effect
        if pos < len(df) and ratio > 0:
            df.iloc[pos, df.columns.get_loc("split")] *= ratio
    return df


class PriceProvider:
    def __init__(self, cache_dir: str | Path, source: str = "yahoo", csv_dir: str | Path | None = None,
                 offline: bool = False, session: requests.Session | None = None):
        self.cache = Path(cache_dir) / "prices"
        self.source = source
        self.csv_dir = Path(csv_dir) if csv_dir else None
        self.offline = offline
        self.session = session or requests.Session()
        self.close_split_adjusted = source == "yahoo"  # csv files give the close as traded
        self.no_split_data: set[str] = set()  # cached before split events were recorded (offline: not refreshed)

    # --------------------------------------------------------------- sources
    def _download_yahoo(self, ticker: str, start: date, end: date) -> pd.DataFrame:
        symbol = ticker.replace(".", "-")  # BRK.B -> BRK-B
        try:
            import logging

            import yfinance as yf
            logging.getLogger("yfinance").setLevel(logging.CRITICAL)
            raw = yf.Ticker(symbol).history(start=start.isoformat(), end=(end + timedelta(days=1)).isoformat(),
                                            interval="1d", auto_adjust=False, actions=True)
            if raw is not None and not raw.empty and "Stock Splits" in raw:
                raw.index = pd.to_datetime(raw.index.date)
                raw["split"] = raw["Stock Splits"].fillna(0.0).replace(0.0, 1.0)  # yfinance: 0 = no split
                return raw.rename(columns={"Close": "close", "Adj Close": "adj_close",
                                           "Volume": "volume"})[COLUMNS].dropna(subset=["close", "adj_close"])
        except ImportError:
            pass
        except Exception:  # yfinance breaks whenever Yahoo changes something; fall through to the raw endpoint
            pass
        params = {"period1": int(datetime(start.year, start.month, start.day, tzinfo=timezone.utc).timestamp()),
                  "period2": int(datetime(end.year, end.month, end.day, tzinfo=timezone.utc).timestamp()) + 86400,
                  "interval": "1d", "events": "div,splits", "includeAdjustedClose": "true"}
        headers = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"}
        last = None
        for attempt in range(3):
            try:
                r = self.session.get(CHART_URL.format(symbol=symbol), params=params, headers=headers, timeout=30)
                if r.status_code == 200:
                    return parse_yahoo_chart(r.json())
                last = f"HTTP {r.status_code}"
            except requests.RequestException as e:
                last = str(e)
            time.sleep(2 ** attempt)
        raise DataUnavailable(f"could not download prices for {ticker}: {last}")

    def _read_csv(self, ticker: str) -> pd.DataFrame:
        if not self.csv_dir:
            raise DataUnavailable("price_source is 'csv' but data.price_csv_dir is not set")
        path = self.csv_dir / f"{ticker}.csv"
        if not path.exists():
            raise DataUnavailable(f"no price file {path}")
        df = pd.read_csv(path)
        df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
        df = df.set_index(pd.to_datetime(df.pop("date")))
        if "adj_close" not in df:
            raise DataUnavailable(f"{path} needs an adj_close column")
        df["close"] = df.get("close", df["adj_close"])
        df["volume"] = df.get("volume", float("nan"))
        split = pd.to_numeric(df["split"], errors="coerce") if "split" in df else pd.Series(1.0, index=df.index)
        df["split"] = split.fillna(1.0).replace(0.0, 1.0)
        return df[COLUMNS].sort_index()

    # ----------------------------------------------------------------- cache
    def history(self, ticker: str, start: date, end: date) -> pd.DataFrame:
        if self.source == "csv":
            df = self._read_csv(ticker)
            return df[(df.index >= pd.Timestamp(start)) & (df.index <= pd.Timestamp(end))]
        path = self.cache / f"{ticker}.csv"
        cached = None
        if path.exists():
            cached = pd.read_csv(path, index_col=0, parse_dates=True)
        need = (cached is None or cached.empty
                or cached.index[0] > pd.Timestamp(start) + pd.Timedelta(days=7)
                or cached.index[-1] < pd.Timestamp(end) - pd.Timedelta(days=1))
        if need and cached is not None and time.time() - path.stat().st_mtime < 6 * 3600:
            need = False  # just refreshed: the gap is a weekend/holiday or a listing date, not stale data
        old_format = cached is not None and "split" not in cached.columns
        need = need or old_format  # cached before split events were recorded: download again once
        if need and not self.offline:
            # Re-download the whole range: adjusted prices are restated after
            # every dividend/split, so appending to an old cache would mix bases.
            try:
                fresh = self._download_yahoo(ticker, start, end)
                if not fresh.empty:
                    write_atomic(path, fresh.to_csv())
                    cached = fresh
            except DataUnavailable:
                if cached is None:
                    raise
        if cached is None or cached.empty:
            raise DataUnavailable(f"no prices for {ticker} (offline={self.offline})")
        if "split" not in cached.columns:  # offline, or the refresh failed: no split is known
            self.no_split_data.add(ticker)
            cached = cached.assign(split=1.0)
        return cached[(cached.index >= pd.Timestamp(start)) & (cached.index <= pd.Timestamp(end))]

    def panel(self, tickers: list[str], start: date, end: date) -> tuple[dict[str, pd.DataFrame], dict[str, str]]:
        """Histories for many tickers. Returns ({field: date x ticker frame},
        {ticker: error}) so one bad ticker does not abort the run."""
        frames, errors = {}, {}
        for t in tickers:
            try:
                frames[t] = self.history(t, start, end)
            except DataUnavailable as e:
                errors[t] = str(e)
                if not frames and len(errors) >= 3:  # nothing works: the source is down or blocked, stop early
                    raise DataUnavailable(f"price source '{self.source}' is not reachable "
                                          f"(first error: {next(iter(errors.values()))[:200]})") from e
        out = {}
        for col in COLUMNS:
            out[col] = pd.DataFrame({t: f[col] for t, f in frames.items()}).sort_index()
        return out, errors
