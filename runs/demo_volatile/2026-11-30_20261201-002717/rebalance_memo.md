# Rebalance proposal - 2026-11-30

> **DEMO: 8 high-volatility stocks chosen to show the pipeline. Illustrative, not a recommendation.**

**Status: PENDING APPROVAL - no trade may be placed until a human approves this proposal**

- Decision date: 2026-11-30  |  Information cutoff (filings public by): 2026-11-27
- Run id: 20261201-002717  |  Research model: anthropic:claude-haiku-5-5  |  Prompt version: 2026-11-v1
- Portfolio value (modelled sleeve): $1,000,000  |  Eligible names: 8

## 1. Summary

As of 2026-11-30, using filings public by 2026-11-27, the pipeline reviewed 8 companies and formed 4 views from 189 verified findings; findings that failed verification and were discarded: 0. Largest increases: AFRM (+5.14%), MRNA (+4.43%), CVNA (+3.18%). Largest reductions: TSLA (-7.52%), PLTR (-2.51%), FCX (-0.55%). The strongest view is AMD (-3.14% alpha versus prior): Third-quarter net revenue rose about 45% year over year to $13.4 billion, driven mainly by Data Center. One-way turnover is 14.60% at an estimated cost of $257. Ex-ante tracking error moves from 8.45% to 1.10% and portfolio volatility from 35.34% to 37.09%. Pre-trade compliance result: all rules pass.

*Narrative: template text (empty draft). The tables below are computed directly and are authoritative.*

## 2. What needs your attention

- Nothing: all compliance rules pass and no limits were relaxed.

## 3. Proposed trades

![Proposed change in weight](trades.png)

| Ticker | Sector | Action | Current | Proposed | Benchmark | Trade | Active after | Trade $ | Shares | Of which views | Main driver |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TSLA | Consumer Discretionary | SELL | 20.00% | 12.48% | 12.50% | -7.52% | -0.02% | -75,239 | -181 | -0.05% | limits and benchmark alignment |
| AFRM | Financials | BUY | 8.00% | 13.14% | 12.50% | +5.14% | +0.64% | +51,392 | +815 | +0.76% | limits and benchmark alignment |
| MRNA | Health Care | BUY | 8.00% | 12.43% | 12.50% | +4.43% | -0.07% | +44,267 | +181 | -0.02% | limits and benchmark alignment |
| CVNA | Consumer Discretionary | BUY | 10.00% | 13.18% | 12.50% | +3.18% | +0.68% | +31,763 | +447 | +0.81% | limits and benchmark alignment |
| PLTR | Information Technology | SELL | 15.00% | 12.49% | 12.50% | -2.51% | -0.01% | -25,090 | -149 | -0.04% | limits and benchmark alignment |
| COIN | Financials | BUY | 10.00% | 11.86% | 12.50% | +1.86% | -0.64% | +18,575 | +178 | -0.53% | limits and benchmark alignment |
| FCX | Materials | SELL | 13.00% | 12.45% | 12.50% | -0.55% | -0.05% | -5,455 | -107 | -0.06% | limits and benchmark alignment |
| AMD | Information Technology | SELL | 12.00% | 11.48% | 12.50% | -0.52% | -1.02% | -5,213 | -12 | -0.88% | own view |

*Of which views* is this proposal minus the proposal the same optimiser makes with the views switched off: it isolates what the LLM-derived views changed. The remainder comes from curing limits, the restricted list and moving an inherited portfolio toward the benchmark.

Cash: 4.00% -> 0.50%. One-way turnover 14.60%; estimated trading cost $257 at 10 bps.

## 4. Effect on portfolio risk (ex-ante, annualised)

| Measure | Current | Proposed |
| --- | --- | --- |
| Volatility | 35.34% | 37.09% |
| Tracking error vs benchmark | 8.45% | 1.10% |
| Beta vs benchmark | 0.92 | 0.99 |
| Expected excess return (model) | 32.08% | 34.62% |
| Active share | 14.50% | 1.82% |
| Top-5 concentration | 70.00% | 63.74% |
| Holdings | 8 | 8 |
| Cash | 4.00% | 0.50% |

| Sector | Current | Proposed | Benchmark | Active after |
| --- | --- | --- | --- | --- |
| Consumer Discretionary | 30.00% | 25.65% | 25.00% | +0.65% |
| Financials | 18.00% | 25.00% | 25.00% | -0.00% |
| Health Care | 8.00% | 12.43% | 12.50% | -0.07% |
| Information Technology | 27.00% | 23.97% | 25.00% | -1.03% |
| Materials | 13.00% | 12.45% | 12.50% | -0.05% |

## 5. Views entering Black-Litterman

| Ticker | Source | Score (z) | Alpha vs prior | Confidence | Prior -> posterior | Filing age (d) | Priced-in haircut | Findings kept / dropped |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CVNA | llm | +2.03 | +2.32% | 0.50 | 32.79% -> 33.94% | 33 | 55% | 5 / 0 |
| AFRM | llm | +0.81 | +2.16% | 0.50 | 34.42% -> 35.47% | 25 | 0% | 13 / 0 |
| COIN | llm | -1.30 | -1.28% | 0.50 | 37.35% -> 36.80% | 32 | 62% | 14 / 0 |
| AMD | llm | -1.15 | -3.14% | 0.42 | 31.77% -> 30.52% | 26 | 0% | 21 / 0 |

Mapping: alpha = IC (0.050) x residual volatility x score x age decay x (1 - priced-in haircut), capped at +/-6%. Names with |score| below 0.5 carry no view. tau = 0.05, risk aversion = 2.5.

## 6. Evidence behind each view

### AMD (-3.14%)

Source: AMD 10-Q for period 2026-09-26 (filed 2026-11-04, 0000002488-26-000191)  
https://www.sec.gov/Archives/edgar/data/2488/000000248826000191/amd-20260926.htm

- **positive, materiality 4/5, demand revenue** (`AMD-26-000191-F01`, added): Third-quarter net revenue rose about 45% year over year to $13.4 billion, driven mainly by Data Center.
  - [MDA-3] "Net revenue for the three months ended September 26, 2026 was $13.4 billion, a 45% increase compared to the prior year period."
  - XBRL check on revenue up: consistent
- **positive, materiality 4/5, demand revenue** (`AMD-26-000191-F02`, modified): Data Center revenue nearly doubled in the quarter, up 97% to $8.5 billion, and was also up 87% for the nine months.
  - [MDA-14] "Data Center net revenue of $8.5 billion for the three months ended September 26, 2026 increased by 97%, compared to net revenue of $4.3 billion for the prior year period."
- **positive, materiality 4/5, margins costs** (`AMD-26-000191-F03`, modified): Operating income for the quarter more than doubled to $2.8 billion from $1.3 billion, and net income rose to $2.4 billion from $1.2 billion.
  - [MDA-5] "Operating income for the three months ended September 26, 2026 was $2.8 billion compared to operating income of $1.3 billion for the prior year period."
  - [MDA-5] "Net income for the three months ended September 26, 2026 was $2.4 billion compared to net income of $1.2 billion for the prior year period."
  - XBRL check on operating_income up: consistent
- ... and 18 more verified finding(s) in `findings.jsonl`

### CVNA (+2.32%)

Source: CVNA 10-Q for period 2026-09-30 (filed 2026-10-28, 0001690820-26-000067)  
https://www.sec.gov/Archives/edgar/data/1690820/000169082026000067/cvna-20260930.htm

- **positive, materiality 4/5, demand revenue** (`CVNA-26-000067-F01`, modified): Retail unit sales rose 39.4% year over year in the quarter, and nine-month retail units rose 39.0%. This volume growth is the main driver of the revenue increase.
  - [MDA-5] "During the three months ended September 30, 2026, the number of vehicles we sold to retail customers increased by 39.4% to 217,385, compared to 155,941 in the three months ended September 30, 2025."
  - XBRL check on revenue up: consistent
- **negative, materiality 3/5, margins costs** (`CVNA-26-000067-F02`, modified): Gross profit grew 32.5%, but gross margin and operating margin both fell year over year, so profit grew more slowly than revenue.
  - [MDA-23] "Total gross profit $ 1,521 $ 1,148 32.5% $ 4,176 $ 3,141 33.0%"
  - XBRL check on gross_margin down: consistent
- **positive, materiality 3/5, liquidity leverage** (`CVNA-26-000067-F03`, added): The company redeemed $1.660 billion of 2030 Senior Secured Notes, which lowered interest expense. The redemption cost a $53 million loss on extinguishment and a $50 million premium.
  - [MDA-46] "due to the redemption of $1.660 billion of principal amount of 2030 Senior Secured Notes for $1.711 billion, which included $50 million of premium"
- ... and 2 more verified finding(s) in `findings.jsonl`

### AFRM (+2.16%)

Source: AFRM 10-Q for period 2026-09-30 (filed 2026-11-05, 0001628280-26-071153)  
https://www.sec.gov/Archives/edgar/data/1820953/000162828026071153/afrm-20260930.htm

- **positive, materiality 4/5, demand revenue** (`AFRM-26-071153-F01`, modified): GMV for the quarter reached $14.4 billion, up about 34% year over year, driven by direct-to-consumer products including Affirm Card and growth in active merchants, consumers and transactions per consumer.
  - [MDA-37] "For the three months ended September 30, 2026, GMV was $14.4 billion which represented an increase of approximately 34% as compared to the same period in 2025."
- **positive, materiality 4/5, demand revenue** (`AFRM-26-071153-F02`, modified): Interest income rose 45% in the quarter, driven mainly by contractual interest on interest-bearing loans as the average loans held for investment grew 38%.
  - [MDA-55] "Interest income increased by $204.0 million, or 45%, for the three months ended September 30, 2026, compared to the same period in 2025."
- **negative, materiality 4/5, accounting controls** (`AFRM-26-071153-F11`, modified): Provision for credit losses rose 59% in the quarter, and the allowance rose to 6.3% of loans held for investment from 5.9%, reflecting a larger balance-sheet loan book and a shift in loan mix.
  - [MDA-65] "Provision for credit losses increased by $96.6 million, or 59%, for the three months ended September 30, 2026, compared to the same period in 2025."
  - [MDA-66] "The allowance for credit losses as a percentage of loans held for investment increased from 5.9% as of September 30, 2025 to 6.3% as of September 30, 2026."
- ... and 10 more verified finding(s) in `findings.jsonl`

### COIN (-1.28%)

Source: COIN 10-Q for period 2026-09-30 (filed 2026-10-29, 0001679788-26-000122)  
https://www.sec.gov/Archives/edgar/data/1679788/000167978826000122/coin-20260930.htm

- **negative, materiality 4/5, demand revenue** (`COIN-26-000122-F01`, modified): Net revenue for the three months ended September 30, 2026 fell to $1.2 billion, and nine-month revenue fell to $3.7 billion from $5.1 billion a year earlier. Transaction revenue and subscription and services revenue both declined.
  - [MDA-3] "For the three and nine months ended September 30, 2026, our net revenue was $1.2 billion and $3.7 billion"
  - XBRL check on revenue down: consistent
- **negative, materiality 4/5, demand revenue** (`COIN-26-000122-F02`, modified): Consumer crypto spot trading volume fell 59% in the quarter and 52% year to date, the main driver of lower transaction revenue. Prediction markets and derivatives growth only partly offset it.
  - [MDA-16] "reflecting a 59% and 52% decrease in consumer Crypto Spot Trading Volume1"
- **negative, materiality 4/5, demand revenue** (`COIN-26-000122-F04`, modified): Assets on Platform fell to $376.6 billion from $515.9 billion a year earlier. The decline is mainly from lower crypto prices, with Bitcoin the main factor, which hits platform-linked revenue and sentiment.
  - [MDA-5] "The decrease in AOP primarily reflects a $160.5 billion decline driven primarily by the decline in prices of certain crypto assets held on our platform"
- ... and 11 more verified finding(s) in `findings.jsonl`


## 7. Findings discarded by the checks

None.

## 8. Pre-trade compliance (independent check)

| Rule | Limit | Value | Result |
| --- | --- | --- | --- |
| fully_allocated | weights + cash = 100% | 100.0000% | PASS |
| long_only | no short positions | min 11.4787% | PASS |
| cash_band | 0.50% to 5.00% | 0.50% | PASS |
| single_name_limit | <= 20.00% | 13.18% (CVNA) | PASS |
| active_weight_limit | |w - b| <= 6.00% | 1.02% (AMD) | PASS |
| restricted_list | no holdings | none held | PASS |
| sector_limit | <= 45.00% | 25.65% (Consumer Discretionary) | PASS |
| sector_active_limit | |active| <= 12.00% | 1.03% (Information Technology) | PASS |
| tracking_error | <= 8.00% | 1.10% | PASS |
| turnover | <= 30.00% one-way | 14.60% | PASS |
| min_holdings | >= 5 | 8 | PASS |

## 9. Exceptions and data notes

- section_not_found:risk_factors:new_filing - TSLA, CVNA, COIN, AFRM
- passages_dropped_for_budget:5 - AMD
- passages_dropped_for_budget:23 - PLTR
- section_not_found:risk_factors:prior_filing - MRNA
- finding_rejected_schema:MRNA-26-000197-F16:('category',) - MRNA
- passages_dropped_for_budget:85 - FCX

## 10. Approval

This document is a proposal. Record a decision with:

```
python -m llmbl approve --run <this folder> --reviewer "<name>" --decision approve|reject --comment "..."
```

Orders are written only after an approval is recorded. Steps 1, 7, 9 and 10 of the workflow (mandate, PM review, compliance sign-off, final approval) remain human decisions.
