# Fixed-income credit: valuation, mandate portfolio and hedging

*[Versión en español](README.es.md)*

**What does a corporate bond portfolio really pay, and which of its risks can be hedged?** This project values 2,255 euro corporate bonds, builds a portfolio under a realistic mandate, hedges it and tests a relative-value strategy, with prices as of 1 October 2025.

**Short answer: it pays for credit, and hedging interest rates does not change that.** Selling rate futures removes 8% to 33% of the weekly variance of the mandate portfolio. Adding iTraxx Main protection raises that to 58%, or 67% if sized with the beta measured in the same sample.

![Hedging](reports/figures/06_hedging.png)

## Results

| Question | Finding |
|---|---|
| Is the input curve sound? | No. Supplied zero rates are 6 to 8 bp too high between 4 and 9 years, against the par rates in the same file. The curve is rebuilt. |
| How much credit premium is there? | The average Z-spread over €STR is 75 bp, and every bond trades below its risk-free value. |
| Is it a liquidity premium? | Not measurably. The most illiquid quintile pays 54 bp more than the most liquid, and 3 bp more after controlling for maturity, rating and seniority. |
| What does the mandate yield? | 3.32% with 12 bonds and a duration of 3.0. Concentration, rating and liquidity guardrails cost about 15 bp. |
| Does equal weighting beat the index? | By 0.7 points a year, with a beta of 1.20 and a survivor-only universe. That is risk and bias, not skill. |
| Do cheap bonds outperform? | By 15 bp a month net of costs, falling to 7 bp in the second half of the sample. They lose when credit widens. |

![Mandate](reports/figures/05_mandate.png)

## Method

1. **Pricing.** Cash flows with ICMA accrual, log-linear discount factors and Z-spreads, vectorised over the universe.
2. **Callable bonds.** Yield to worst: the call is assumed only when it lowers the yield. Calling every bond on its first date would redeem at 100 bonds that trade at 94.
3. **Spread model.** Cross-sectional regression with errors clustered by issuer.
4. **Mandate.** Mixed-integer linear programme (HiGHS) that maximises yield at the ask, with up to 20 bonds, a 3-year duration limit, issue and issuer caps, and a 10% high-yield bucket that also counts unrated bonds.
5. **Hedging.** DV01, CS01 and key-rate sensitivities, checked against realised weekly P&L with futures roll days removed.
6. **Relative value.** Monthly residual yield against comparable bonds, traded with a one-day lag and bid-ask costs.

The full reasoning is in the [notebook](notebooks/credit_portfolio_analysis.ipynb). Titles and charts are in English and the commentary is in Spanish.

![Relative value](reports/figures/07_relative_value.png)

## Limits

- **Survivorship.** The file only contains bonds alive in October 2025. Every backtest is flattered by this, above all those that buy high yields.
- **Look-ahead.** Ratings, issue sizes and bid-ask spreads are those of the last day.
- **Short sample.** Two years and 23 monthly observations, with no credit crisis.
- **Fixed-to-floating bonds** are valued to their call date, because the coupon after the reset is unknown. 150 of the 345 trade below par and carry extension risk.
- **The scenario table is optimistic.** It assumes that the CDS index moves one for one with the bonds. Over the last year the portfolio moved 1.8 times its theoretical sensitivity.

## Reproduce

```bash
pip install -r requirements.txt -e .
pytest
python scripts/make_synthetic_data.py   # random sample with the original file format
python scripts/run_analysis.py          # under a minute
```

The original data were course material and are [not included](data/README.md). The synthetic sample runs the whole pipeline but does not reproduce the figures above. Aggregate results from the original data are in [`reports/results.json`](reports/results.json).

```
src/credit_bonds/   curve, bonds, spreads, mandate, backtest, hedging, relative_value
notebooks/          annotated analysis
tests/              25 tests: closed-form checks, constraints, no look-ahead
scripts/            synthetic data and full run
```

---

*The original coursework was submitted to Instituto BME by Daniel Gallego Sánchez, Alonso Díaz Tapia and Cristian Camilo Morales Tapias. This repository is a new, extended version by Daniel Gallego Sánchez.*
