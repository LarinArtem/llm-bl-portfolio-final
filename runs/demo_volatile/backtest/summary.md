# Backtest summary: 2023-01-03 to 2026-11-30

> **DEMO: 8 high-volatility stocks chosen to show the pipeline. Illustrative, not a recommendation.**

47 decision dates (monthly), trades executed 1 day(s) later at 10 bps one-way. IC setting: 0.05 (calibrated).
- `llm_views` research model: anthropic:claude-haiku-5-5
- `keyword_views` research model: mock:lexicon-v1

![Growth of 1](growth.png)

| Portfolio | Return p.a. | Volatility | Sharpe | Max drawdown | Tracking error | Information ratio | Turnover p.a. | Total cost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LLM views | 80.53% | 45.28% | 1.44 | -37.42% | 1.48% | 0.45 | 78.00% | 0.59% |
| Keyword views | 77.34% | 45.16% | 1.40 | -37.66% | 0.82% | -1.42 | 73.47% | 0.56% |
| No views | 78.86% | 45.29% | 1.42 | -37.79% | 0.35% | -0.72 | 71.26% | 0.55% |
| Equal weight | 78.90% | 45.48% | 1.42 | -37.88% | 0.05% | -3.24 | 75.80% | 0.59% |
| Benchmark | 79.17% | 45.48% | 1.42 | -37.87% | 0.00% | n/a | 75.80% | 0.00% |

## Did the views add value?

- **LLM views minus No views:** 0.93% per year (t = 1.34; block-bootstrap 95% interval -0.81% to 2.42%; the interval includes zero, so this sample does not distinguish the two).
- **Keyword views minus No views:** -0.92% per year (t = -2.22; block-bootstrap 95% interval -1.93% to 0.06%; the interval includes zero, so this sample does not distinguish the two).

`No views` is the same optimiser, limits, costs and dates with the views switched off, so this difference isolates what the views contributed after the trading they caused. `No views` is not identical to the benchmark: the cash floor, the restricted list and the 5%/25% rule still apply to it.

## Signal quality (information coefficient)

Rank correlation between each name's score on a decision date and its beta-adjusted return afterwards.

- 21-day horizon: mean IC 0.111 over 46 dates (positive on 54%; t = 2.01 after adjusting for overlapping windows).
- 63-day horizon: mean IC 0.130 over 45 dates (positive on 60%; t = 1.22 after adjusting for overlapping windows).

The mapping assumes IC = 0.05. If the measured IC is not reliably above zero, the views are not earning their active risk and the assumption should be lowered (or `ic_mode: calibrated` used, which shrinks toward the measured value and floors it at zero).

## Research pipeline statistics

- Findings that passed verification: 3271; discarded: 4
  - quote_not_found_in_source: 4
- LLM calls that failed in `llm_views`: none
- LLM calls that failed in `keyword_views`: none

## Events

- None: every proposal passed compliance without relaxed limits.

## How to read this

- The universe is the current list of names, so companies that failed or were acquired are missing (survivorship bias).
- An LLM may have been trained on text written after these filings. Point-in-time data handling cannot remove that; `research.anonymize: true` reduces it, and only periods after the model's training cutoff are clean.
- One backtest is one sample path; treat the interval above, not the point estimate, as the result.
