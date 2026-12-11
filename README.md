# LLM views + Black-Litterman portfolio construction

MGT 8803 final project. An LLM reads what changed in each company's newest 10-K or 10-Q. Code then checks every claim against the filing text and the reported XBRL figures. The findings that pass become Black-Litterman views, a cost-aware optimizer proposes trades within the investment policy, an independent compliance check runs, and a named person approves or rejects. A walk-forward backtest measures whether the views add value.

**The pipeline only proposes.** It never changes holdings, and it writes an order list only after a person records an approval.

## Contents

```
config/
  settings.yaml            settings for the 30-stock portfolio (model, data, views, risk, optimizer, backtest)
  universe.yaml            the 30 large caps
  ips.yaml                 investment policy limits
  holdings.csv             current holdings
  overrides.yaml           human overrides of findings and views (applied and logged)
  demo_volatile.yaml       settings for the 8-stock portfolio
  demo_volatile/           its universe, policy limits and holdings
llmbl/                     the Python package (see "Stages and code")
scripts/run_portfolio.py   refresh, propose, backtest and build the dashboard in one command
tests/                     76 tests on synthetic data (fixtures/sample_run is a synthetic run of fictional companies)
runs/
  2026-11-25_20261126-005513/        30 large caps: proposal
  backtest/                          30 large caps: backtest
  demo_volatile/
    2026-11-30_20261201-002717/      8 volatile stocks: proposal
    backtest/                        8 volatile stocks: backtest
```

Each proposal folder holds the rebalance memo (`rebalance_memo.md`), the proposed weights (`proposal.csv`), views (`views.csv`), every finding with its quote and check results (`findings.jsonl`), the raw research (`research.json`), the compliance results (`compliance.json`), a manifest of inputs and settings (`manifest.json`), a trade chart and the dashboard page. Each backtest folder holds `summary.md`, the daily values of every portfolio (`nav.csv`), their weights, the performance table (`metrics.csv`), the information coefficient (`ic.csv`) and the LLM usage and cost.

## Setup

Python 3.10 or newer.

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python -m pytest -q               # 76 tests, no network or API key needed
```

## View the included results

The dashboard is one HTML page that walks through a proposal stage by stage, with the backtest on its last tab. It needs no network and no API key.

```bash
python -m llmbl dashboard                                     # 30 large caps
python -m llmbl dashboard --config config/demo_volatile.yaml  # 8 volatile stocks
```

You can also open `dashboard.html` in either proposal folder directly.

## The two portfolios

| | 30 large caps | 8 volatile stocks |
| --- | --- | --- |
| Stocks | 30 U.S. large caps across 9 sectors | TSLA, CVNA, AMD, PLTR, COIN, AFRM, MRNA, FCX |
| Benchmark | Market-cap weighted, 5% cap per stock | Equal weighted (12.5% each) |
| Main limits | ±3% active per stock, 8% per stock, 3% tracking error, 15+ holdings, 5%/25% diversification test | ±6% active per stock, 20% per stock, 8% tracking error, 5+ holdings |
| Portfolio value | $10 million | $1 million |
| Included proposal | As of 25 Nov 2026, Claude Sonnet 5.5 | As of 30 Nov 2026, Claude Haiku 5.5 |
| Included backtest | 3 Jan 2023 to 25 Nov 2026, 47 monthly decisions, Claude Haiku 5.5, fixed IC 0.05 | 3 Jan 2023 to 30 Nov 2026, 47 monthly decisions, Claude Haiku 5.5, calibrated IC |
| LLM views minus no views | −0.47% a year (95% interval −2.68% to +1.83%) | +0.93% a year (95% interval −0.81% to +2.42%) |
| Information coefficient, 21 days | −0.055 (t = −1.48) | 0.111 (t = 2.01) |
| LLM cost of the backtest | about $4.50 | about $1.40 |

Neither difference is statistically significant. The 30-stock backtest was run with an earlier version of the code (fixed IC, before the split-adjusted market caps and the change that makes the no-views portfolio hold the benchmark). To compare the two portfolios on the same settings, rerun it after the setup under "Run on live data" (this replaces `runs/backtest`; rename that folder first to keep it):

```bash
python -m llmbl fetch --history
python -m llmbl backtest --model claude-haiku-5-5 --end 2026-11-30
```

## Run on live data

1. Create `config/settings.local.yaml` containing `data: {sec_user_agent: "Your Name you@university.edu"}` (the SEC refuses requests without a contact address). For the 8-stock portfolio, put the same line in `config/demo_volatile.local.yaml`. These files are merged over the settings and are ignored by git.
2. Set the API key in the same terminal: `set ANTHROPIC_API_KEY=...` (cmd) or `$env:ANTHROPIC_API_KEY="..."` (PowerShell). Without a key, add `--llm mock` to use the free keyword reader.

```bash
python -m llmbl fetch                       # latest filing pairs, XBRL facts and prices; prints coverage gaps
python -m llmbl run                         # stages 1-6: writes runs/<date>_<id>/ with the rebalance memo
python -m llmbl dashboard                   # opens the newest proposal
python -m llmbl approve --run runs/<folder> --reviewer "Name" --decision approve --comment "..."
python -m llmbl monitor                     # new filings, large moves and drift since the last proposal
python -m llmbl fetch --history             # every filing since 2021 (needed for backtests)
python -m llmbl backtest --model claude-haiku-5-5
```

Add `--config config/demo_volatile.yaml` to any command for the 8-stock portfolio. Or run everything in one go (refresh, proposal, backtest, dashboard; the previous backtest is kept as `backtest_<date-time>`):

```bash
python scripts/run_portfolio.py
python scripts/run_portfolio.py --config config/demo_volatile.yaml
```

Downloads and LLM replies are cached under `data/`, so a second run is free and can use `--offline`. This folder ships without that cache: the first `fetch` downloads the data again, and LLM calls are paid again.

**Keeping LLM costs down.** `--model claude-haiku-5-5` is about 20 times cheaper per token than Sonnet 5.5. `--cache-only` never makes a new paid call. `python -m llmbl pilot` researches about 10 filings and projects a backtest's cost before spending. `python -m llmbl prefetch` sends a backtest's requests as one batch at half price. `--max-calls 1` and a later `--start` read less text.

## Stages and code

| Stage | What happens | Code |
| --- | --- | --- |
| 1. Mandate (person) | Universe, holdings, benchmark and policy limits; eligibility filter (history, price, liquidity) | `config.py`, `pipeline.py` |
| 2. Filings (code) | EDGAR filings, XBRL facts and prices, all point in time; Risk Factors and MD&A compared with the previous filing of the same form | `data/` |
| 3. LLM research | Tool-less calls on the changed passages; the model fills a fixed template backed by an exact quote | `research/` |
| 4. Checks and views (code) | Six checks per finding; score, alpha by Grinold's rule, confidence; Black-Litterman | `views/`, `risk.py` |
| 5. Portfolio (code) | Cost-aware optimization within the limits; separately coded compliance check | `portfolio/` |
| 6. Approval (person) | Rebalance memo, dashboard, approval record and order list | `report/`, `approval.py` |
| 7. Backtest (code) | Monthly replay since 2023: LLM views, keyword views, no views, equal weight, benchmark | `backtest/` |

## Main design choices

- **The LLM never produces a return, a weight or a rating.** It fills bounded fields (direction, materiality 1 to 5, horizon, confidence, an exact quote); everything that turns them into numbers is deterministic code.
- **Every finding is checked.** Its quote must appear in a passage the model was shown, the filing must predate the decision, and any claim about a reported figure must agree with XBRL. Failed findings stay in the audit trail with the reason.
- **Scores are compared across companies.** A company's score is the average of its verified findings rated 3 or more, z-scored across the universe; companies without news get no view.
- **Alpha = IC × residual volatility × score** (Grinold), faded with filing age (90-day half-life), reduced if the stock already moved in the view's direction, and capped at ±6%. In the backtest the IC is calibrated toward the IC measured so far, floored at zero.
- **The prior is implied by the benchmark**, so with no views the optimizer holds the benchmark; every active position has to be justified by a view.
- **Limits are never relaxed silently.** An infeasible proposal is marked "waiver required" and cannot be approved without `--acknowledge-waivers`.
- **Filings are untrusted text.** No tools are given to the model, passages are delimited, and passages that address an AI are withheld and listed for a person to read.

## Limitations

- The LLM may know what happened after a filing (look-ahead); company names are masked, but only filings after the model's training cutoff are a clean test.
- The universes are today's lists (survivorship), and the 8 volatile stocks were chosen with hindsight to show the pipeline. They are illustrative, not a recommendation.
- Costs are a flat 10 basis points per unit traded with no market impact; prices come from Yahoo.
- Sections are found by headings; a filing with an unusual layout can leave a company without a view (listed in the memo).

References: Black & Litterman (1992); He & Litterman (1999); Grinold & Kahn (2000); Ledoit & Wolf (2004); Maginn et al. (2007).
