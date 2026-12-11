"""Point-in-time financial metrics from SEC XBRL 'company facts'.

These numbers are the *trusted* side of the pipeline: they come from the
structured data the company filed, not from the LLM, and they are used to
check the LLM's claims (Stage 4) and to size the benchmark (shares
outstanding).

Every fact carries the date it was filed. A query "as of" a date only sees
facts filed on or before that date, and for a restated period it sees the
value as first reported, so backtests cannot peek at later restatements.
"""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

# metric -> ordered list of us-gaap concepts (filers use different tags; first hit wins per period)
FLOW_CONCEPTS = {
    "revenue": ["RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues",
                "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueNet",
                "RevenuesNetOfInterestExpense"],
    "net_income": ["NetIncomeLoss", "ProfitLoss"],
    "operating_income": ["OperatingIncomeLoss"],
    "gross_profit": ["GrossProfit"],
    "operating_cash_flow": ["NetCashProvidedByUsedInOperatingActivities"],
    "eps": ["EarningsPerShareDiluted", "EarningsPerShareBasic"],
}
STOCK_CONCEPTS = {
    "cash": ["CashAndCashEquivalentsAtCarryingValue",
             "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"],
    "debt": ["LongTermDebt", "LongTermDebtNoncurrent", "DebtAndCapitalLeaseObligations"],
    "total_assets": ["Assets"],
    "equity": ["StockholdersEquity"],
}
RATIO_METRICS = {"gross_margin": ("gross_profit", "revenue"),
                 "operating_margin": ("operating_income", "revenue")}
METRICS = sorted(set(FLOW_CONCEPTS) | set(STOCK_CONCEPTS) | set(RATIO_METRICS))
FLAT_BAND = 0.01  # |change| under 1% (or 0.2pt for margins) counts as flat: neither confirms nor contradicts


class Fundamentals:
    def __init__(self, ticker: str, facts_json: dict | None):
        self.ticker = ticker
        self._facts = (facts_json or {}).get("facts", {})
        self._cache: dict[str, pd.DataFrame] = {}
        # answers are pure functions of their arguments, so they are remembered (a backtest asks the
        # same questions for every portfolio and decision date)
        self._yoy_memo: dict[tuple, dict | None] = {}
        self._shares_memo: dict[date, tuple[float, date] | None] = {}

    # ---------------------------------------------------------------- tables
    def _concept(self, taxonomy: str, concept: str) -> pd.DataFrame:
        key = f"{taxonomy}:{concept}"
        if key in self._cache:
            return self._cache[key]
        rows = []
        units = self._facts.get(taxonomy, {}).get(concept, {}).get("units", {})
        for unit, items in units.items():
            for it in items:
                if "end" not in it or "filed" not in it or it.get("val") is None:
                    continue
                rows.append((it.get("start"), it["end"], float(it["val"]), it["filed"], it.get("form", ""), unit))
        df = pd.DataFrame(rows, columns=["start", "end", "val", "filed", "form", "unit"])
        if not df.empty:
            for c in ("start", "end", "filed"):
                df[c] = pd.to_datetime(df[c]).dt.date
            df["days"] = [(e - s).days if isinstance(s, date) and s == s else 0
                          for s, e in zip(df["start"], df["end"])]
            # value as first reported for each period
            df = df.sort_values("filed").drop_duplicates(["start", "end", "unit"], keep="first")
        self._cache[key] = df
        return df

    def _arrays(self, taxonomy: str, concept: str) -> tuple[np.ndarray, ...] | None:
        """The concept table as plain arrays (filed and end as day numbers, days, value),
        in the table's order, which is by filing date. None if there are no facts."""
        key = f"{taxonomy}:{concept}#arrays"
        if key not in self._cache:
            df = self._concept(taxonomy, concept)
            self._cache[key] = None if df.empty else (
                np.array([d.toordinal() for d in df["filed"]], dtype=np.int64),
                np.array([d.toordinal() for d in df["end"]], dtype=np.int64),
                df["days"].to_numpy(dtype=np.int64), df["val"].to_numpy(dtype=float))
        return self._cache[key]

    def _period_value(self, concepts: list[str], end: date, as_of: date,
                      days: int | None) -> tuple[float, int] | None:
        """Value for the period ending at `end` (within 5 days). `days` is the
        wanted duration (None = balance-sheet item). Returns (value, duration)
        of the most recently filed match."""
        for concept in concepts:
            arr = self._arrays("us-gaap", concept)
            if arr is None:
                continue
            filed, ends, dur, val = arr
            mask = (filed <= as_of.toordinal()) & (np.abs(ends - end.toordinal()) <= 5)
            if days is not None:
                mask &= np.abs(dur - days) <= 12
            idx = np.flatnonzero(mask)
            if idx.size:
                j = idx[-1]  # rows are in filing-date order, so the last match is the latest filed
                return float(val[j]), int(dur[j])
        return None

    def _durations_at(self, concepts: list[str], end: date, as_of: date) -> list[int]:
        out = set()
        for concept in concepts:
            arr = self._arrays("us-gaap", concept)
            if arr is None:
                continue
            filed, ends, dur, _ = arr
            mask = (filed <= as_of.toordinal()) & (np.abs(ends - end.toordinal()) <= 5)
            out |= {int(d) for d in dur[mask] if d > 0}
        return sorted(out)

    # ----------------------------------------------------------------- public
    def yoy(self, metric: str, report_date: date, as_of: date, annual: bool) -> dict | None:
        """Year-over-year change of `metric` for the period ending `report_date`.

        Returns {'current', 'prior', 'change', 'kind'} or None when the data is
        not available. `change` is a relative change for levels and a
        difference in points for margins.
        """
        key = (metric, report_date, as_of, annual)
        if key not in self._yoy_memo:
            self._yoy_memo[key] = self._yoy(metric, report_date, as_of, annual)
        r = self._yoy_memo[key]
        return dict(r) if r is not None else None

    def _yoy(self, metric: str, report_date: date, as_of: date, annual: bool) -> dict | None:
        if metric in RATIO_METRICS:
            num, den = RATIO_METRICS[metric]
            a = self._pair(FLOW_CONCEPTS[num], report_date, as_of, annual, flow=True)
            b = self._pair(FLOW_CONCEPTS[den], report_date, as_of, annual, flow=True)
            if not a or not b or b[0] == 0 or b[1] == 0:
                return None
            cur, prev = a[0] / b[0], a[1] / b[1]
            return {"current": cur, "prior": prev, "change": cur - prev, "kind": "points"}
        flow = metric in FLOW_CONCEPTS
        concepts = FLOW_CONCEPTS.get(metric) or STOCK_CONCEPTS.get(metric)
        if not concepts:
            return None
        pair = self._pair(concepts, report_date, as_of, annual, flow)
        if not pair or pair[1] == 0:
            return None
        cur, prev = pair
        return {"current": cur, "prior": prev, "change": (cur - prev) / abs(prev), "kind": "relative"}

    def _pair(self, concepts: list[str], end: date, as_of: date, annual: bool,
              flow: bool) -> tuple[float, float] | None:
        prior_end = end - timedelta(days=365)
        if not flow:
            cur = self._period_value(concepts, end, as_of, None)
            prev = self._period_value(concepts, prior_end, as_of, None)
            return (cur[0], prev[0]) if cur and prev else None
        durations = self._durations_at(concepts, end, as_of)
        if not durations:
            return None
        # 10-K: the fiscal year. 10-Q: the quarter if reported, else year-to-date
        # (cash-flow statements are year-to-date only).
        target = max(durations) if annual else min(durations)
        cur = self._period_value(concepts, end, as_of, target)
        prev = self._period_value(concepts, prior_end, as_of, target)
        return (cur[0], prev[0]) if cur and prev else None

    def direction(self, metric: str, report_date: date, as_of: date, annual: bool) -> str | None:
        """'up', 'down', 'flat', or None if unknown."""
        r = self.yoy(metric, report_date, as_of, annual)
        if r is None:
            return None
        band = 0.002 if r["kind"] == "points" else FLAT_BAND
        return "flat" if abs(r["change"]) < band else ("up" if r["change"] > 0 else "down")

    def snapshot(self, report_date: date, as_of: date, annual: bool) -> dict[str, dict]:
        """All metrics that can be computed for a filing; shown to the LLM as
        trusted context and to the human reviewer in the memo."""
        out = {}
        for m in METRICS:
            r = self.yoy(m, report_date, as_of, annual)
            if r is not None:
                out[m] = r
        return out

    def shares_outstanding(self, as_of: date) -> float | None:
        """Most recently filed share count as of the date, as reported (see
        `shares_outstanding_dated`)."""
        got = self.shares_outstanding_dated(as_of)
        return None if got is None else got[0]

    def shares_outstanding_dated(self, as_of: date) -> tuple[float, date] | None:
        """(count, the date the count is in the units of) for the most recently
        filed share count as of the date. A stock split after that date makes
        the count stale until the next filing; `DataStore.market_caps` adjusts
        for it. Companies with several share classes report cover-page counts
        per class, which the company-facts API omits; the diluted
        weighted-average count is the fallback."""
        if as_of not in self._shares_memo:
            self._shares_memo[as_of] = self._shares_outstanding(as_of)
        return self._shares_memo[as_of]

    def _shares_outstanding(self, as_of: date) -> tuple[float, date] | None:
        for taxonomy, concept in (("dei", "EntityCommonStockSharesOutstanding"),
                                  ("us-gaap", "CommonStockSharesOutstanding"),
                                  ("us-gaap", "WeightedAverageNumberOfDilutedSharesOutstanding"),
                                  ("us-gaap", "WeightedAverageNumberOfSharesOutstandingBasic")):
            arr = self._arrays(taxonomy, concept)
            if arr is None:
                continue
            filed, ends, _, val = arr
            idx = np.flatnonzero((filed <= as_of.toordinal()) & (val > 0))
            if idx.size:  # latest filed, and of those the latest period end (lexsort is stable)
                j = idx[np.lexsort((ends[idx], filed[idx]))[-1]]
                # a cover-page count is as of its own date; counts in the financial statements are restated
                # for splits up to the day the statements are issued (ASC 260), so they are in that day's units
                units_date = ends[j] if taxonomy == "dei" else filed[j]
                return float(val[j]), date.fromordinal(int(units_date))
        return None
