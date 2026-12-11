"""Configuration: the human-set Investment Policy Statement (IPS), the stock
universe, current holdings, and model settings.

Everything a human is accountable for (Stage 1 of the proposal) lives in plain
files under ``config/`` so it can be reviewed and version-controlled. The
pipeline only reads these files; it never writes to them.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

CASH = "CASH"


def _build(cls, raw: dict[str, Any] | None):
    """Build a dataclass from a dict, rejecting unknown keys (typos in a
    config file should fail loudly, not be silently ignored)."""
    raw = dict(raw or {})
    known = {f.name for f in fields(cls)}
    unknown = set(raw) - known
    if unknown:
        raise ValueError(f"Unknown {cls.__name__} setting(s): {sorted(unknown)}")
    return cls(**raw)


# --------------------------------------------------------------------------- IPS
@dataclass
class IPS:
    """Investment limits. All weights are fractions of net asset value."""

    benchmark: str = "capped_cap_weighted"  # capped_cap_weighted | cap_weighted | equal_weighted | file
    benchmark_cap: float = 0.05             # per-name cap for capped_cap_weighted
    benchmark_file: str | None = None       # csv: ticker,weight (benchmark == "file")
    max_weight: float = 0.08                # single-name cap
    max_active_weight: float = 0.03         # |w_i - b_i|
    max_sector_weight: float = 0.40
    max_sector_active: float = 0.06         # |sector w - sector b|
    cash_min: float = 0.005
    cash_max: float = 0.05
    max_tracking_error: float = 0.03        # ex-ante, annualised
    max_turnover: float = 0.20              # one-way, per rebalance
    min_holdings: int = 15
    # Investment Company Act s.5(b)(1) "diversified" test, the 5%/25% part:
    # positions larger than `issuer_threshold` may total at most `issuer_aggregate`.
    diversified_fund_rule: bool = True
    issuer_threshold: float = 0.05
    issuer_aggregate: float = 0.25
    restricted: list[str] = field(default_factory=list)  # may not be bought; held names are sold

    def validate(self) -> None:
        if not 0 <= self.cash_min <= self.cash_max < 1:
            raise ValueError("IPS: need 0 <= cash_min <= cash_max < 1")
        if self.max_weight <= 0 or self.max_tracking_error <= 0:
            raise ValueError("IPS: max_weight and max_tracking_error must be positive")
        if self.benchmark not in {"capped_cap_weighted", "cap_weighted", "equal_weighted", "file"}:
            raise ValueError(f"IPS: unknown benchmark type {self.benchmark!r}")


# ---------------------------------------------------------------------- settings
@dataclass
class DataCfg:
    cache_dir: str = "data/cache"
    offline: bool = False                   # True: never touch the network, cache only
    sec_user_agent: str = ""                # SEC requires "Name email"; or env SEC_USER_AGENT
    price_source: str = "yahoo"             # yahoo | csv
    price_csv_dir: str | None = None        # for price_source == "csv": <dir>/<TICKER>.csv
    history_start: str = "2019-01-01"
    forms: list[str] = field(default_factory=lambda: ["10-K", "10-Q"])
    filing_lag_days: int = 1                # a filing is usable this many trading days after it is filed
    max_price_staleness_days: int = 5       # calendar days; older prices flag the name as stale
    max_filing_age_days: int = 150          # newest filing older than this -> no view (stale research)


@dataclass
class EligibilityCfg:
    min_history_days: int = 252
    min_price: float = 5.0
    min_adv_usd: float = 5e6                # 60-day median dollar volume


@dataclass
class ResearchCfg:
    provider: str = "anthropic"             # anthropic | mock
    model: str = "claude-sonnet-5-5"
    max_tokens: int = 16000                 # output cap per call, thinking included; billed only for tokens used
    sections: list[str] = field(default_factory=lambda: ["mdna", "risk_factors"])
    max_passage_chars: int = 1800
    max_chars_per_call: int = 45000
    max_calls_per_filing: int = 3
    anonymize: bool = False                 # mask company name/ticker in prompts (reduces LLM look-ahead)
    mock_hallucination_rate: float = 0.0    # mock provider only: fabricates quotes to exercise the checks
    effort: str | None = None               # low | medium | high | xhigh | max; None = the model's default
    structured_output: bool = False         # anthropic: the API enforces the findings JSON schema
    price_input_per_mtok: float | None = None   # USD per million tokens; None = table in research/usage.py
    price_output_per_mtok: float | None = None
    concurrency: int = 4                    # companies researched at once (API calls only); 1 = one at a time
    compact_diff: bool = True               # reworded passages: changed sentences marked, unchanged ones sent once
    skip_date_only_changes: bool = True     # do not send passages whose only change is a date roll-forward

    def __post_init__(self) -> None:
        if self.concurrency < 1:
            raise ValueError("research.concurrency must be at least 1")
        if self.effort is not None and self.effort not in ("low", "medium", "high", "xhigh", "max"):
            raise ValueError(f"research.effort must be low, medium, high, xhigh, max or null, not {self.effort!r}")
        if self.max_calls_per_filing < 1:
            raise ValueError("research.max_calls_per_filing must be at least 1")


@dataclass
class ViewCfg:
    ic: float = 0.05                        # assumed information coefficient of the score
    ic_mode: str = "fixed"                  # fixed | calibrated (backtest: shrunk realised IC, floored at 0)
    ic_shrink_obs: int = 24                 # prior weight, in rebalance-date observations
    alpha_cap: float = 0.06                 # max |alpha| per name, annualised
    z_min: float = 0.5                      # |score| below this -> no view
    z_winsor: float = 2.5
    min_names_scored: int = 5               # need a cross-section before any view is issued
    half_life_days: int = 90                # alpha decay with filing age (calendar days)
    base_confidence: float = 0.5            # 0.5 == He-Litterman default (view as certain as prior)
    min_confidence: float = 0.10
    max_confidence: float = 0.70
    priced_in_enabled: bool = True
    priced_in_sigmas: float = 2.0           # a move this many residual sigmas in the view's direction = fully priced
    priced_in_max_haircut: float = 0.75
    momentum_view: bool = False             # optional quantitative 12-1 momentum view (same in every arm)
    momentum_ic: float = 0.03
    min_materiality: int = 1                # findings rated below this (1-5) stay in the audit trail, unscored

    def __post_init__(self) -> None:
        if self.ic_mode not in ("fixed", "calibrated"):
            raise ValueError(f"views.ic_mode must be fixed or calibrated, not {self.ic_mode!r}")
        if not 1 <= self.min_materiality <= 5:
            raise ValueError("views.min_materiality must be between 1 and 5")


OPTIMIZER_COVS = ("sample", "posterior")


@dataclass
class RiskCfg:
    lookback_days: int = 504
    min_days: int = 252
    risk_aversion: float = 2.5
    tau: float = 0.05
    risk_free: float = 0.04                 # annualised, for Sharpe ratios and cash
    # covariance in the optimiser's risk term. sample: with no views it holds the benchmark.
    # posterior (Black-Litterman's Sigma + M): with no views it holds benchmark / (1 + tau), the rest in cash
    optimizer_cov: str = "sample"

    def __post_init__(self) -> None:
        if self.optimizer_cov not in OPTIMIZER_COVS:
            raise ValueError(f"risk.optimizer_cov must be one of {', '.join(OPTIMIZER_COVS)}, not {self.optimizer_cov!r}")


@dataclass
class OptCfg:
    cost_bps: float = 10.0                  # one-way trading cost
    cost_horizon_years: float = 1.0         # amortisation horizon of the cost vs. annual alpha
    min_trade: float = 0.0005               # trades smaller than this are dropped
    max_repair_rounds: int = 3


REBALANCE_SCHEDULES = ("monthly", "quarterly", "filings")


@dataclass
class BacktestCfg:
    start: str | None = None
    end: str | None = None
    rebalance: str = "monthly"              # monthly | quarterly | filings (after each batch of new filings)
    batch_days: int = 7                     # filings: calendar days a batch stays open after its first filing
    trade_lag_days: int = 1                 # decide on day t, trade at the close of t + lag
    ic_horizon_days: int = 63
    bootstrap_draws: int = 2000

    def __post_init__(self) -> None:
        if self.rebalance not in REBALANCE_SCHEDULES:
            raise ValueError(f"backtest.rebalance must be one of {', '.join(REBALANCE_SCHEDULES)}, "
                             f"not {self.rebalance!r}")
        if self.batch_days < 0:
            raise ValueError("backtest.batch_days must be 0 or more")


@dataclass
class Settings:
    root: Path
    universe_file: str = "config/universe.yaml"
    ips_file: str = "config/ips.yaml"
    holdings_file: str = "config/holdings.csv"
    overrides_file: str | None = "config/overrides.yaml"
    output_dir: str = "runs"
    portfolio_value: float = 10_000_000.0   # used when holdings are given as weights
    data_label: str = ""                    # banner printed on every report, e.g. for synthetic data
    data: DataCfg = field(default_factory=DataCfg)
    eligibility: EligibilityCfg = field(default_factory=EligibilityCfg)
    research: ResearchCfg = field(default_factory=ResearchCfg)
    views: ViewCfg = field(default_factory=ViewCfg)
    risk: RiskCfg = field(default_factory=RiskCfg)
    optimizer: OptCfg = field(default_factory=OptCfg)
    backtest: BacktestCfg = field(default_factory=BacktestCfg)

    def path(self, rel: str | None) -> Path | None:
        if rel is None:
            return None
        p = Path(rel)
        return p if p.is_absolute() else self.root / p

    def fingerprint(self) -> str:
        """Hash of every setting that can change results (for the audit trail)."""
        d = asdict(self)
        d.pop("root")
        return hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:16]


_SECTIONS = {"data": DataCfg, "eligibility": EligibilityCfg, "research": ResearchCfg,
             "views": ViewCfg, "risk": RiskCfg, "optimizer": OptCfg, "backtest": BacktestCfg}


def load_settings(path: str | Path) -> Settings:
    """Read a settings file, then merge `<name>.local.yaml` from the same folder
    over it (section by section) if that file exists, so that personal values
    such as the SEC contact address stay out of the shared file."""
    path = Path(path).resolve()
    raw = yaml.safe_load(path.read_text()) or {}
    local = path.with_name(f"{path.stem}.local{path.suffix}")
    if local.exists():
        for key, val in (yaml.safe_load(local.read_text()) or {}).items():
            raw[key] = {**raw[key], **val} if isinstance(val, dict) and isinstance(raw.get(key), dict) else val
    # paths in the settings file are relative to the project root = parent of config/
    root = Path(raw.pop("root", path.parent.parent if path.parent.name == "config" else path.parent))
    if not root.is_absolute():
        root = (path.parent / root).resolve()
    kwargs: dict[str, Any] = {"root": root}
    for key, cls in _SECTIONS.items():
        kwargs[key] = _build(cls, raw.pop(key, None))
    top = {f.name for f in fields(Settings)} - set(_SECTIONS) - {"root"}
    unknown = set(raw) - top
    if unknown:
        raise ValueError(f"Unknown top-level setting(s): {sorted(unknown)}")
    kwargs.update(raw)
    return Settings(**kwargs)


def load_ips(path: str | Path) -> IPS:
    ips = _build(IPS, yaml.safe_load(Path(path).read_text()))
    ips.restricted = [t.upper() for t in ips.restricted]
    ips.validate()
    return ips


# ---------------------------------------------------------------------- universe
@dataclass(frozen=True)
class Security:
    ticker: str
    name: str
    sector: str


def load_universe(path: str | Path) -> list[Security]:
    raw = yaml.safe_load(Path(path).read_text())
    secs = [Security(str(r["ticker"]).upper(), str(r.get("name", r["ticker"])), str(r["sector"]))
            for r in raw["securities"]]
    tickers = [s.ticker for s in secs]
    if len(set(tickers)) != len(tickers):
        raise ValueError("Universe contains duplicate tickers")
    return secs


# ---------------------------------------------------------------------- holdings
def load_holdings(path: str | Path) -> pd.DataFrame:
    """Read current holdings. Columns: ``ticker`` and either ``shares`` or
    ``weight``. A row with ticker CASH carries cash (dollars in the ``shares``
    column, or a weight)."""
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    if "ticker" not in df or not ({"shares", "weight"} & set(df.columns)):
        raise ValueError("holdings file needs 'ticker' and 'shares' or 'weight' columns")
    df["ticker"] = df["ticker"].astype(str).str.upper().str.strip()
    if df["ticker"].duplicated().any():
        raise ValueError("holdings file contains duplicate tickers")
    return df


def holdings_to_weights(holdings: pd.DataFrame, prices: pd.Series, tickers: list[str],
                        portfolio_value: float) -> tuple[pd.Series, float, float, dict[str, float]]:
    """Convert holdings to weights of the *modelled sleeve* at the given prices.

    `tickers` are the names the model can handle today. Returns (stock weights
    indexed by `tickers`, cash weight, sleeve NAV in dollars, {ticker: dollars}
    held outside the model). Holdings the model cannot price or analyse are
    never traded or guessed at: they are carved out, reported, and left for a
    human decision; weights are expressed relative to what remains.
    """
    h = holdings.set_index("ticker")
    held_outside = [t for t in h.index if t != CASH and t not in tickers]
    if "weight" in h.columns and h["weight"].notna().any():
        w = h["weight"].astype(float)
        total = w.sum()
        if not 0.99 <= total <= 1.01:
            raise ValueError(f"holdings weights sum to {total:.4f}, expected 1")
        values = w / total * portfolio_value
        cash_usd = float(values.get(CASH, 0.0))
        outside = {t: float(values[t]) for t in held_outside if values[t] > 0}
        values = values.reindex(tickers).fillna(0.0)
    else:
        sh = h["shares"].astype(float)
        cash_usd = float(sh.get(CASH, 0.0))
        px = prices.reindex(sh.index)
        outside = {t: float(sh[t] * px[t]) if px[t] == px[t] else float("nan") for t in held_outside if sh[t] > 0}
        values = (sh.reindex(tickers).fillna(0.0) * prices.reindex(tickers)).fillna(0.0)
    nav = float(values.sum() + cash_usd)
    if nav <= 0:
        raise ValueError("holdings have no value at current prices")
    return values / nav, cash_usd / nav, nav, outside
