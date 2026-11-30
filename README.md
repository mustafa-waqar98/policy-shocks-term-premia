# Fed shocks and the term premium

[![tests](https://github.com/mustafa-waqar98/policy-shocks-term-premia/actions/workflows/ci.yml/badge.svg)](https://github.com/mustafa-waqar98/policy-shocks-term-premia/actions/workflows/ci.yml)
[![dashboard](https://github.com/mustafa-waqar98/policy-shocks-term-premia/actions/workflows/refresh.yml/badge.svg)](https://mustafa-waqar98.github.io/policy-shocks-term-premia/)

**Live dashboard: https://mustafa-waqar98.github.io/policy-shocks-term-premia/**

When the Fed surprises the market, the 10-year Treasury yield moves. This project asks *why* it moves:
because investors now expect a different path for the policy rate, or because they want a different
premium for holding duration risk. The answer matters for anyone trading the curve. A move driven by
expectations tends to show up across the front end and persist with the policy path; a move driven by
the term premium is about risk appetite and supply, can reverse, and hedges differently.

The project combines two well-known pieces of empirical macro-finance and links them:

1. **A term structure model** (Adrian, Crump and Moench 2013) that splits every point on the Treasury
   curve, every day since 1961, into an expected short-rate path and a term premium.
2. **High-frequency monetary policy shocks** built from 30-minute futures price changes around every
   FOMC announcement since 1990, decomposed two ways:
   - *target vs path* (Gurkaynak, Sack and Swanson 2005): did the Fed surprise on today's rate or on
     guidance about future rates?
   - *policy vs information* (Jarocinski and Karadi 2020): was the surprise a tightening (stocks fall)
     or a signal about the economy (stocks rise)?
3. **Transmission**: event regressions and local projections (Jorda 2005) tracing how each type of
   shock moves expected rates and the term premium over the following three months, split by
   regime (pre-2008 vs the QE and post-QE era), plus a split of 5y5y forwards into expected rates vs
   term premium and real vs breakeven inflation.

Everything is rebuilt from public data every weekday by GitHub Actions and published to the dashboard.

## Findings

Per 10bp shock, FOMC announcements 1990 to 2026. Full tables, robustness checks and charts are on the dashboard.

1. **Rate surprises and guidance surprises move the term premium in opposite directions.** A surprise in today's
   decision raises 10y expected rates by 3.2bp on the day and lowers the 10y term premium by 2.3bp. A guidance
   (path) surprise leaves the term premium flat on the day, then it builds to +7.4bp after 20 trading days.
2. **The guidance effect is a post-2008 phenomenon.** Zero before 2008 (-0.3bp), +17bp since. The response of real
   yields to a tightening shows the same split: +3bp before, +26bp after.
3. **It lands in the far future, and in real rates.** After a guidance surprise the 5y5y forward rises 10.9bp
   over 20 days. Of that, 9.7bp is term premium and 1.2bp expected rates. The real 5y5y forward (TIPS) rises
   13.6bp while breakevens barely move (+2.0bp, not significant). This is the real term premium channel of
   Hanson and Stein (2015).
4. **Robust to the usual objections.** Inside the post-2008 sample, the 20-day guidance effect on the 10y term
   premium is +17.1bp (t 2.7); excluding the 35 balance sheet announcement meetings +17.0bp (t 2.2); excluding
   2020 +16.9bp; scheduled meetings only +12.0bp (t 3.1); only guidance surprises where stocks fell +16.6bp (t 2.5); with a
   small-sample bias-corrected VAR +13.8bp (t 2.0). Full tables in the dashboard's robustness section.
5. **Weak but real at a single meeting.** Since 2008, the real 5y5y forward moved in the direction of the
   meeting-day 2y move over the next 20 trading days after 66% of the 94 meetings where the 2y moved at least 3bp,
   against 54% in 20-day windows with no meeting (p = 0.02, two-sided, block bootstrap). "Real moves more than
   breakeven" shows no edge at all (63% vs 64%): it is how TIPS behave, not a Fed effect. See
   `src/tpshock/transmission/single_meeting.py`.
6. **Tracked live.** The same single-meeting rule is graded on every FOMC decision since Warsh became chair
   (he dropped forward guidance in June 2026) in the dashboard's scorecard, updated every weekday. For
   comparison, the rule shows no edge in 2003 to 2007 (52% of 31 meetings against 60%). See
   `src/tpshock/transmission/scorecard.py`.
7. **It builds for a month, then fades.** Traced day by day, the post-2008 term premium response peaks around
   day 20 (+17bp) and is back to +3bp by day 60. It is a month-long drift, not a permanent shift.
8. **Treasury supply news moves the long end the expected way, but only a little.** On the 41 quarterly refunding
   statements since 2009 with no FOMC meeting within a day, the 10y rises 1.2bp per $10bn of extra
   10-year-equivalent coupon supply (t 2.5; 2.3bp without February 2009). The median size change is about $4bn,
   so a typical refunding is worth half a basis point to a basis point, small next to the guidance effect. Monthly
   private duration supply rises almost every year, so it can't be separated from time (correlation 0.97 across
   post-2008 meetings). See `src/tpshock/supply/`.

Caveats: the TIPS pieces start in 2003 (204 meetings) and use par yields; bands are wide beyond 20 trading days;
model-based term premium levels are less reliable than their changes.

## Can you trade it?

Predictable yields don't automatically mean predictable returns: some of any yield change is already
priced into the curve's forwards. So the backtests trade **excess returns** (holding a bond minus the
T-bill, which nets out carry and roll-down), entering at the close of the meeting day, when the
30-minute surprise is already known.

```bash
PYTHONPATH=src python -m tpshock.strategy                    # hold 20 days, 0.25bp cost per side
PYTHONPATH=src python -m tpshock.strategy --hold 10 --cost 0.5 --delay 1
```

It prints every rule on three instruments (a 10-year zero off the model curve, the 10-year Treasury from
FRED, and a duration-matched 5s10s curve trade) for 1990-2007, 2008-2016, 2017 on and meetings after the
research, plus holding-period and late-entry tables and a placebo. It writes
`data/processed/strategy_summary.csv`, `strategy_trades.csv` and a cumulative P&L chart.

Since 2008, held 20 days, after a 0.25bp-per-side cost (bp of price per trade):

| Rule | 10y zero | 10y Treasury | Trades |
|---|---|---|---|
| Short after hawkish guidance surprises, long after dovish | +48 (t 2.1), 57% right | +33 (t 1.8) | 150 |
| The same, sized by the surprise | +81 (t 2.6) | +57 (t 2.2) | 150 |
| Follow the 2-year's move on the day (FRED data only) | -4 (t -0.2) | -10 (t -0.5) | 133 |
| Benchmark: always short | -26 (t -1.1) | -16 (t -0.9) | 150 |

What to take from it:
- **The excess-return version holds up.** Across all 161 meetings since 2008, a 10bp guidance surprise
  predicts a 20-day excess return of about -170bp of price on the 10-year zero (t -3.2) and -122bp on the
  10-year Treasury (t -2.8): yields rise ~17bp more than the forwards implied.
- **It needs the intraday surprise.** Following the 2-year's close-to-close move, which anyone can do
  with FRED, makes nothing; on ordinary days with no meeting it makes nothing either. The daily 2-year
  move mixes the Fed surprise with everything else that day.
- **It fails where it should.** Before 2008 the same guidance rule loses money (-22bp, t -1.0), matching
  the absence of the effect.
- **Most of it comes early.** Held 5 or 10 days it is stronger (t 3.2 and 3.5); entering 5 days late
  leaves almost nothing.
- **It is lumpy.** Positive in 10 of 19 years; 2008, 2022 and 2023 carry much of it. Drawdowns run to
  14-18% of notional on the 10-year zero.
- **It is in-sample.** The effect was found on these same meetings, so 2017 on is a stability check, not
  out of sample. The "After the research" row, which starts in December 2026, is the real test.
- The 10-year zero is built from the fitted Fed curve; the DGS10 version uses a par yield with a duration
  approximation. Neither is a futures return; a desk would check it with Treasury futures.

## What it is useful for

- **Daily curve attribution.** Was yesterday's 10bp selloff in the 10y expectations or term premium?
- **FOMC post-mortem.** For each meeting: the size of the surprise, whether the market read it as
  policy or as information, and how the 10y move split between the two components.
- **Pre-meeting scenarios.** The dashboard's scenario tool maps a hypothetical surprise (for example a
  hawkish dot plot, which is a path shock) into the historical average response of the 2y, 10y,
  expected rates, term premium, breakevens, credit spreads and the dollar.

## Validation

Both building blocks are checked against published series, and the checks run on every rebuild:

| Component | Benchmark | Result |
|---|---|---|
| ACM term premium | NY Fed published ACM series | correlation 0.9996 in levels, 0.96 in daily changes, 0.99 on FOMC days; average gap about 1bp after anchoring to the T-bill rate (18bp when using the curve's own 1-month point) |
| FOMC shocks (pc1, MP, CBI, both decompositions) | Jarocinski and Karadi published shocks | identical to 8 decimal places on all meetings |
| ACM estimator | simulated curve with a known term premium | recovers term premium dynamics (correlation > 0.95), see `tests/test_acm.py` |
| Bias correction | simulated curve | raises VAR persistence, leaves fitted yields unchanged, see `tests/test_acm.py` |

## Repository layout

```
src/tpshock/
  data/            downloaders and loaders (Fed GSW curve, JK surprises, FRED, NY Fed ACM)
  models/acm.py    the ACM term structure model
  shocks/          policy factor, target/path, policy/information decompositions
  transmission/    event regressions and local projections with Newey-West errors
  supply/          Treasury supply: debt by security (MSPD) minus Fed holdings (SOMA), refunding statements
  strategy/        event backtests on excess returns: rules, instruments, costs, placebo (python -m tpshock.strategy)
  site/            static dashboard builder (Plotly + Jinja); theme.py holds the validated colour roles
  pipeline.py      the end-to-end steps
  cli.py           `tpshock <step>` command
tests/             unit tests, simulation tests and replication tests
docs/
  methodology.md   the maths, with references
  learning/        plain-language notes written alongside the code
  roadmap.md       what comes next
.github/workflows/ CI (lint + tests) and the daily data refresh and deploy
```

## Running it

Needs Python 3.10 or newer.

```bash
make setup      # create a virtual environment and install
make all        # download data, estimate, build the site
make serve      # view the dashboard at http://localhost:8000
make test       # lint and run the tests
```

Individual steps: `tpshock fetch | fit | validate | shocks | transmit | site | all`.

The supply data is monthly, so it runs by hand, about once a month, and writes small files to `data/reference/`:

```bash
PYTHONPATH=src python -m tpshock.supply fetch
PYTHONPATH=src python -m tpshock.supply build
```

## Data

- Federal Reserve Board, [Gurkaynak, Sack and Wright Treasury yield curve](https://www.federalreserve.gov/data/nominal-yield-curve.htm)
- Jarocinski and Karadi, [updated FOMC surprises and shocks](https://github.com/marekjarocinski/jkshocks_update_fed) (CC BY 4.0)
- Federal Reserve Bank of New York, [ACM term premia](https://www.newyorkfed.org/research/data_indicators/term-premia-tabs) (validation only)
- FRED: breakevens, TIPS yields, Baa spread, broad dollar index, GDP
- US Treasury, [Monthly Statement of the Public Debt](https://fiscaldata.treasury.gov/datasets/monthly-statement-public-debt/) (every marketable security outstanding) and [auction results](https://fiscaldata.treasury.gov/datasets/treasury-securities-auctions-data/) (refunding sizes and dates)
- Federal Reserve Bank of New York, [SOMA holdings](https://www.newyorkfed.org/markets/soma-holdings) by security

## References

- Adrian, T., Crump, R. and Moench, E. (2013). Pricing the term structure with linear regressions. *Journal of Financial Economics* 110(1).
- Gurkaynak, R., Sack, B. and Swanson, E. (2005). Do actions speak louder than words? *International Journal of Central Banking* 1(1).
- Gurkaynak, R., Sack, B. and Wright, J. (2007). The U.S. Treasury yield curve: 1961 to the present. *Journal of Monetary Economics* 54(8).
- Hanson, S. and Stein, J. (2015). Monetary policy and long-term real rates. *Journal of Financial Economics* 115(3).
- Jarocinski, M. and Karadi, P. (2020). Deconstructing monetary policy surprises: the role of information shocks. *AEJ: Macroeconomics* 12(2).
- Jorda, O. (2005). Estimation and inference of impulse responses by local projections. *American Economic Review* 95(1).
- Nakamura, E. and Steinsson, J. (2018). High-frequency identification of monetary non-neutrality. *Quarterly Journal of Economics* 133(3).

## License

Code under MIT. Data belongs to its providers under their terms.
