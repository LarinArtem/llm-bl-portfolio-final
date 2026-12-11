# Backtest summary: 2023-01-03 to 2026-11-25

47 decision dates (monthly), trades executed 1 day(s) later at 10 bps one-way. IC setting: 0.05 (fixed).
- `llm_views` research model: anthropic:claude-haiku-5-5
- `keyword_views` research model: mock:lexicon-v1

![Growth of 1](growth.png)

| Portfolio | Return p.a. | Volatility | Sharpe | Max drawdown | Tracking error | Information ratio | Turnover p.a. | Total cost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| LLM views | 18.14% | 12.57% | 1.07 | -17.73% | 1.96% | -0.85 | 73.15% | 0.53% |
| Keyword views | 18.90% | 12.33% | 1.14 | -16.47% | 1.70% | -0.61 | 80.50% | 0.58% |
| No views | 18.80% | 11.85% | 1.18 | -15.80% | 0.65% | -1.82 | 14.00% | 0.09% |
| Equal weight | 21.07% | 12.42% | 1.28 | -15.85% | 2.47% | 0.31 | 32.18% | 0.25% |
| Benchmark | 20.14% | 12.36% | 1.22 | -16.12% | 0.00% | n/a | 23.26% | 0.00% |

## Did the views add value?

- **LLM views minus No views:** -0.47% per year (t = -0.45; block-bootstrap 95% interval -2.68% to 1.83%; the interval includes zero, so this sample does not distinguish the two).
- **Keyword views minus No views:** 0.15% per year (t = 0.17; block-bootstrap 95% interval -1.39% to 1.80%; the interval includes zero, so this sample does not distinguish the two).

`No views` is the same optimiser, limits, costs and dates with the views switched off, so this difference isolates what the views contributed after the trading they caused. `No views` is not identical to the benchmark: the cash floor, the restricted list and the 5%/25% rule still apply to it.

## Signal quality (information coefficient)

Rank correlation between each name's score on a decision date and its beta-adjusted return afterwards.

- 21-day horizon: mean IC -0.055 over 46 dates (positive on 46%; t = -1.48 after adjusting for overlapping windows).
- 63-day horizon: mean IC -0.050 over 44 dates (positive on 50%; t = -0.84 after adjusting for overlapping windows).

The mapping assumes IC = 0.05. If the measured IC is not reliably above zero, the views are not earning their active risk and the assumption should be lowered (or `ic_mode: calibrated` used, which shrinks toward the measured value and floors it at zero).

## Research pipeline statistics

- Findings that passed verification: 10645; discarded: 10
  - quote_not_found_in_source: 10

## Events

- None: every proposal passed compliance without relaxed limits.

## How to read this

- The universe is the current list of names, so companies that failed or were acquired are missing (survivorship bias).
- An LLM may have been trained on text written after these filings. Point-in-time data handling cannot remove that; `research.anonymize: true` reduces it, and only periods after the model's training cutoff are clean.
- One backtest is one sample path; treat the interval above, not the point estimate, as the result.
