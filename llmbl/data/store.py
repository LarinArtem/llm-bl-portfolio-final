"""One place that owns all retrieved data (Stage 2) and answers point-in-time
questions about it: "what did we know on date X?".
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import Security, Settings
from ..fileio import write_atomic
from .edgar import DataUnavailable, EdgarClient, Filing
from .fundamentals import Fundamentals
from .prices import PriceProvider
from .sections import EXTRACTOR_VERSION, extract_sections, strip_invisible


def _is_share_split(ratio: float) -> bool:
    """A split or reverse split is a ratio of small whole numbers (2, 3, 10, 3-for-2, 1-for-10);
    a spin-off adjustment such as 1.061 is not."""
    for x in (ratio, 1 / ratio):
        for q in (1, 2, 3, 4):
            if round(x * q) != q and abs(x * q - round(x * q)) < 1e-3:
                return True
    return False


class DataStore:
    def __init__(self, settings: Settings, universe: list[Security],
                 edgar: EdgarClient | None = None, prices: PriceProvider | None = None):
        self.s = settings
        self.universe = universe
        self.tickers = [u.ticker for u in universe]
        cache = settings.path(settings.data.cache_dir)
        self.cache = cache
        self.edgar = edgar or EdgarClient(cache, settings.data.sec_user_agent, offline=settings.data.offline)
        self.price_provider = prices or PriceProvider(cache, settings.data.price_source,
                                                      settings.path(settings.data.price_csv_dir),
                                                      offline=settings.data.offline)
        self.errors: dict[str, list[str]] = {}
        self._filings: dict[str, list[Filing]] = {}
        self._fund: dict[str, Fundamentals] = {}
        self._sections: dict[str, dict[str, str]] = {}
        self.adj = self.close = self.volume = pd.DataFrame()
        self.splits = pd.DataFrame()  # split ratio on the day each split took effect, 1 otherwise

    def _err(self, ticker: str, msg: str) -> None:
        self.errors.setdefault(ticker, [])
        if msg not in self.errors[ticker]:
            self.errors[ticker].append(msg)

    # ----------------------------------------------------------------- prices
    def load_prices(self, end: date) -> None:
        start = date.fromisoformat(self.s.data.history_start)
        panel, errors = self.price_provider.panel(self.tickers, start, end)
        for t, e in errors.items():
            self._err(t, f"prices: {e}")
        self.close, self.adj, self.volume = panel["close"], panel["adj_close"], panel["volume"]
        self.splits = panel["split"].fillna(1.0) if "split" in panel else pd.DataFrame()
        stale = sorted(getattr(self.price_provider, "no_split_data", ()))
        if stale:
            self._err("prices", f"cached before stock splits were recorded ({', '.join(stale)}): run once without "
                                f"--offline to refresh; until then market caps can be off after a split")

    def trading_days(self) -> pd.DatetimeIndex:
        return self.adj.index

    def returns(self) -> pd.DataFrame:
        return self.adj.pct_change(fill_method=None)

    # ---------------------------------------------------------------- filings
    def filings(self, ticker: str) -> list[Filing]:
        if ticker not in self._filings:
            try:
                start = date.fromisoformat(self.s.data.history_start)
                self._filings[ticker] = self.edgar.filings(ticker, tuple(self.s.data.forms), start=start)
            except DataUnavailable as e:
                self._err(ticker, f"filings: {e}")
                self._filings[ticker] = []
        return self._filings[ticker]

    def latest_pair(self, ticker: str, cutoff: date) -> tuple[Filing, Filing] | None:
        """Newest filing public by `cutoff`, paired with the previous filing of
        the same form (10-K vs prior 10-K, 10-Q vs prior 10-Q) so that like is
        compared with like."""
        usable = [f for f in self.filings(ticker) if f.filing_date <= cutoff]
        if not usable:
            return None
        new = usable[-1]
        prior = [f for f in usable[:-1] if f.form == new.form and f.report_date < new.report_date]
        return (new, prior[-1]) if prior else None

    def sections(self, f: Filing) -> dict[str, str]:
        """Extracted MD&A / Risk Factors text for a filing (cached on disk). A cached
        entry in which an older extractor found a section missing is extracted
        again once, keeping the cached text if the filing cannot be read."""
        if f.accession in self._sections:
            return self._sections[f.accession]
        path = Path(self.cache) / "sections" / f"{f.accession}.json"
        try:  # a damaged file counts as missing: the filing is read again
            sec = json.loads(path.read_text())
        except (OSError, ValueError):
            sec = None
        if isinstance(sec, dict):
            if sec.pop("_extractor", 1) < EXTRACTOR_VERSION and not all(sec.values()):
                try:  # fill the gaps only: a section found before keeps its text, so its cached replies stay valid
                    fresh = extract_sections(self.edgar.filing_html(f), f.form)
                    sec = {k: sec.get(k) or v for k, v in fresh.items()}
                    write_atomic(path, json.dumps({**sec, "_extractor": EXTRACTOR_VERSION}))
                except DataUnavailable as e:
                    missing = ", ".join(k for k, v in sec.items() if not v)
                    self._err(f.ticker, f"filing {f.accession}: {missing} not found by an older extractor, and the "
                                        f"filing could not be read again to look for it ({e})")
        else:
            try:
                sec = extract_sections(self.edgar.filing_html(f), f.form)
            except DataUnavailable as e:
                self._err(f.ticker, f"filing {f.accession}: {e}")
                return {}
            write_atomic(path, json.dumps({**sec, "_extractor": EXTRACTOR_VERSION}))
        sec = {k: strip_invisible(v) for k, v in sec.items()}  # entries cached before invisible characters were removed
        self._sections[f.accession] = sec
        return sec

    def fundamentals(self, ticker: str) -> Fundamentals:
        if ticker not in self._fund:
            try:
                self._fund[ticker] = Fundamentals(ticker, self.edgar.company_facts(ticker))
            except DataUnavailable as e:
                self._err(ticker, f"fundamentals: {e}")
                self._fund[ticker] = Fundamentals(ticker, None)
        return self._fund[ticker]

    def market_caps(self, as_of: pd.Timestamp, tickers: list[str], known: date | None = None) -> pd.Series:
        """Point-in-time market capitalisation (NaN where shares are unknown): shares
        outstanding on `as_of` times the close. The share count is the latest filed by
        `known` (the information cutoff; default `as_of`), carried through any split
        since, and put in the units of the close, which Yahoo adjusts for splits."""
        px = self.close.loc[:as_of].ffill().iloc[-1]
        known = known or as_of.date()
        caps = {}
        for t in tickers:
            got = self.fundamentals(t).shares_outstanding_dated(known)
            price = px.get(t, np.nan)
            caps[t] = got[0] * self.split_factor(t, got[1], as_of) * price if got and price == price else np.nan
        return pd.Series(caps, dtype=float)

    def split_factor(self, ticker: str, units_date: date, as_of: pd.Timestamp) -> float:
        """What a share count in `units_date`'s units times the close on `as_of` is
        multiplied by to give the market cap on `as_of`. Two parts:

        * the count is carried through the share splits between `units_date` and
          `as_of` (NVDA, 10-for-1 on 2024-06-10: 2.46bn shares counted in May are
          24.6bn in June, until a filing reports the new count);
        * a split-adjusted close (Yahoo) is put back to the price as traded, undoing
          every adjustment after `as_of`. Yahoo also records spin-offs as fractional
          "splits" (HON 1.061 on 2025-10-30): those adjust the close but not the share
          count, so they count here and not in the first part."""
        if ticker not in self.splits:
            return 1.0
        s = self.splits[ticker]
        real = s[(s.index > pd.Timestamp(units_date)) & (s.index <= as_of)]
        factor = float(real[[_is_share_split(r) for r in real]].prod())
        if getattr(self.price_provider, "close_split_adjusted", True):
            factor *= float(s[s.index > as_of].prod())
        return factor

    # ------------------------------------------------------------- bulk fetch
    def fetch_all(self, end: date, history: bool = False, progress=print) -> pd.DataFrame:
        """Download what the pipeline needs and report coverage. By default
        only the newest comparable pair of filings per company (enough for a
        live proposal); `history=True` downloads every filing since
        `history_start`, which a backtest needs."""
        self.load_prices(end)
        rows = []
        for i, t in enumerate(self.tickers, 1):
            fl = self.filings(t)
            if not history:
                pair = self.latest_pair(t, end)
                fl = sorted(pair, key=lambda f: f.filing_date) if pair else fl[-1:]
            n_ok = 0
            for f in fl:
                sec = self.sections(f)
                n_ok += bool(sec.get("mdna")) or bool(sec.get("risk_factors"))
            self.fundamentals(t)
            last_px = self.adj[t].dropna().index[-1].date() if t in self.adj and self.adj[t].notna().any() else None
            rows.append({"ticker": t, "filings": len(fl), "filings_with_sections": n_ok,
                         "latest_filing": fl[-1].filing_date if fl else None,
                         "price_days": int(self.adj[t].notna().sum()) if t in self.adj else 0,
                         "last_price": last_px, "issues": "; ".join(self.errors.get(t, []))})
            progress(f"[{i}/{len(self.tickers)}] {t}: {len(fl)} filings, {rows[-1]['price_days']} price days")
        return pd.DataFrame(rows)
