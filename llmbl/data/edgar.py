"""SEC EDGAR retrieval: filing index, filing documents and XBRL company facts.

Uses only the SEC's public, key-less endpoints:

* ``https://www.sec.gov/files/company_tickers.json``        ticker -> CIK
* ``https://data.sec.gov/submissions/CIK##########.json``   filing index
* ``https://www.sec.gov/Archives/edgar/data/<cik>/<acc>/<doc>``  the filing
* ``https://data.sec.gov/api/xbrl/companyfacts/CIK##########.json``  financials

The SEC's fair-access policy requires a descriptive User-Agent with contact
details and at most 10 requests per second; both are enforced here. Everything
downloaded is cached on disk, so a run can be repeated (and audited) offline.
"""
from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

import requests

from ..fileio import write_atomic

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/{name}"
FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
DOC_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{acc}/{doc}"


class DataUnavailable(RuntimeError):
    """Raised when data is neither cached nor retrievable. Callers turn this
    into a 'missing data' exception for the affected company rather than
    guessing."""


@dataclass(frozen=True)
class Filing:
    ticker: str
    cik: int
    accession: str        # e.g. 0000320193-24-000123
    form: str             # 10-K | 10-Q
    filing_date: date     # public availability date
    report_date: date     # fiscal period end
    primary_doc: str

    @property
    def url(self) -> str:
        return DOC_URL.format(cik=self.cik, acc=self.accession.replace("-", ""), doc=self.primary_doc)

    @property
    def ref(self) -> str:
        return f"{self.ticker} {self.form} for period {self.report_date} (filed {self.filing_date}, {self.accession})"


class EdgarClient:
    def __init__(self, cache_dir: str | Path, user_agent: str = "", offline: bool = False,
                 max_requests_per_sec: float = 8.0, index_max_age_hours: float = 12.0,
                 session: requests.Session | None = None):
        self.cache = Path(cache_dir) / "edgar"
        self.offline = offline
        self.user_agent = user_agent or os.environ.get("SEC_USER_AGENT", "")
        self.min_interval = 1.0 / max_requests_per_sec
        self.index_max_age = timedelta(hours=index_max_age_hours)
        self.session = session or requests.Session()
        self._lock = threading.Lock()
        self._last_request = 0.0
        self._ticker_map: dict[str, int] | None = None
        self.requests_made = 0

    # ------------------------------------------------------------------ http
    def _fetch(self, url: str) -> bytes:
        if self.offline:
            raise DataUnavailable(f"offline mode and not cached: {url}")
        if "@" not in self.user_agent:
            raise DataUnavailable(
                "SEC requires a User-Agent identifying you, e.g. 'Jane Doe jane@university.edu'. "
                "Set data.sec_user_agent in settings.yaml or the SEC_USER_AGENT environment variable.")
        headers = {"User-Agent": self.user_agent, "Accept-Encoding": "gzip, deflate"}
        last_err: Exception | None = None
        for attempt in range(4):
            with self._lock:  # global throttle, also across threads
                wait = self.min_interval - (time.monotonic() - self._last_request)
                if wait > 0:
                    time.sleep(wait)
                self._last_request = time.monotonic()
            try:
                resp = self.session.get(url, headers=headers, timeout=60)
                self.requests_made += 1
            except requests.RequestException as e:  # network error: retry
                last_err = e
                time.sleep(2 ** attempt)
                continue
            if resp.status_code == 200:
                return resp.content
            if resp.status_code in (429, 500, 502, 503, 504):  # throttled / transient
                last_err = RuntimeError(f"HTTP {resp.status_code}")
                time.sleep(2 ** (attempt + 1))
                continue
            raise DataUnavailable(f"HTTP {resp.status_code} for {url}")
        raise DataUnavailable(f"failed after retries: {url} ({last_err})")

    def _cached(self, url: str, path: Path, max_age: timedelta | None = None) -> bytes:
        """Return cached bytes, refreshing when older than `max_age`. If a
        refresh fails, a stale copy is better than nothing for index files."""
        if path.exists():
            fresh = max_age is None or self.offline or (
                datetime.now() - datetime.fromtimestamp(path.stat().st_mtime) < max_age)
            if fresh:
                return path.read_bytes()
        try:
            content = self._fetch(url)
        except DataUnavailable:
            if path.exists():
                return path.read_bytes()
            raise
        write_atomic(path, content)  # never leave a half-written cache file
        return content

    # --------------------------------------------------------------- lookups
    def cik(self, ticker: str) -> int:
        if self._ticker_map is None:
            raw = json.loads(self._cached(TICKERS_URL, self.cache / "company_tickers.json",
                                          max_age=timedelta(days=7)))
            self._ticker_map = {str(v["ticker"]).upper(): int(v["cik_str"]) for v in raw.values()}
        key = ticker.upper()
        for cand in (key, key.replace(".", "-"), key.replace("-", ".")):  # BRK.B vs BRK-B
            if cand in self._ticker_map:
                return self._ticker_map[cand]
        raise DataUnavailable(f"ticker {ticker} not found in SEC ticker list")

    def _submission_pages(self, cik: int) -> list[dict]:
        name = f"CIK{cik:010d}.json"
        main = json.loads(self._cached(SUBMISSIONS_URL.format(name=name),
                                       self.cache / "submissions" / name, max_age=self.index_max_age))
        pages = [main["filings"]["recent"]]
        # older filings are paginated into extra files
        for extra in main["filings"].get("files", []):
            pages.append(json.loads(self._cached(SUBMISSIONS_URL.format(name=extra["name"]),
                                                 self.cache / "submissions" / extra["name"])))
        return pages

    def filings(self, ticker: str, forms: tuple[str, ...] = ("10-K", "10-Q"),
                start: date | None = None, end: date | None = None) -> list[Filing]:
        """All filings of the requested forms, oldest first. Amendments
        (10-K/A, 10-Q/A) are excluded: they restate, they are not new periods."""
        cik = self.cik(ticker)
        out: dict[str, Filing] = {}
        for page in self._submission_pages(cik):
            n = len(page["accessionNumber"])
            for i in range(n):
                form = page["form"][i]
                if form not in forms or not page["primaryDocument"][i] or not page["reportDate"][i]:
                    continue
                fdate = date.fromisoformat(page["filingDate"][i])
                if (start and fdate < start) or (end and fdate > end):
                    continue
                acc = page["accessionNumber"][i]
                out[acc] = Filing(ticker.upper(), cik, acc, form, fdate,
                                  date.fromisoformat(page["reportDate"][i]), page["primaryDocument"][i])
        return sorted(out.values(), key=lambda f: (f.filing_date, f.accession))

    def filing_html(self, f: Filing) -> str:
        path = self.cache / "filings" / str(f.cik) / f.accession / f.primary_doc
        raw = self._cached(f.url, path)  # filings are immutable: cache forever
        return raw.decode("utf-8", errors="replace")

    def company_facts(self, ticker: str) -> dict:
        cik = self.cik(ticker)
        path = self.cache / "companyfacts" / f"CIK{cik:010d}.json"
        return json.loads(self._cached(FACTS_URL.format(cik=cik), path, max_age=self.index_max_age))
