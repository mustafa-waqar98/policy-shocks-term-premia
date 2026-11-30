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
priced into the curve's forwards. So every test trades **excess returns** (holding a bond minus the
T-bill, which nets out carry and roll-down), entering at the close of the meeting day, when the
30-minute surprise is already known.

```bash
PYTHONPATH=src python -m tpshock.strategy             # the full suite (also runs inside `make all`)
PYTHONPATH=src python -m tpshock.strategy --perm 2000 # faster, p-values move a little
PYTHONPATH=src python -m tpshock.strategy --simple    # the first, simpler backtest
```

The dashboard section "Can you trade it?" draws every number below, and every strategy, including the
ones that fail.

### The rules against look-ahead

1. **Real-time signals.** The guidance surprise is rebuilt at each meeting using only earlier meetings:
   the target/path split is re-estimated on an expanding window (40 meetings minimum), so a 2009 trade
   never uses a 2020 regression. A model-free version (eurodollar move minus the past-only response to
   the rate surprise) checks the model isn't doing the work.
2. **Known at the close.** Entry is the meeting-day close. The surprise is measured in a 30-minute window
   that ends hours earlier.
3. **Past-only scaling.** Anything sized or filtered (volatility, the Fed's share of duration) uses data
   up to the meeting only; balance-sheet data is lagged two months for publication.
4. **Excess returns, net of 0.25bp of yield per side.**
5. **One trade at a time.** A new meeting before the old trade ends closes the old one.
6. **Parameters fixed in advance.** A 20-day hold for everything; the walk-forward version picks its hold
   only from trades that had already finished.
7. **Everything is shown.** 13 strategies are tested as one family. Each gets a permutation p-value (the
   same signals shuffled across meetings 10,000 times, keeping returns and costs), adjusted with Holm for
   testing 13 at once, and a deflated Sharpe ratio (Bailey and Lopez de Prado). Two strategies are
   expected to fail and are in the family anyway.
8. **A live test.** Meetings from December 2026 on are reported separately and nothing is retuned.

### Results, 10-year zero, 2008 on (bp of price per trade; divide by 10 for bp of yield)

| Strategy | Per trade | t | t, by year | Without best 3 years | Holm p |
|---|---|---|---|---|---|
| Guidance surprise, real time (the main strategy) | +45 | 2.0 | 1.4 | -1% | 0.08 |
| The same, sized by the surprise | +81 | 2.5 | 2.0 | +13% | 0.01 |
| Walk-forward holding period | +33 | 2.5 | 1.5 | +0% | 0.03 |
| Policy-type surprises only | +70 | 2.4 | 2.0 | +17% | 0.08 |
| Raw futures surprise, no model | +42 | 1.8 | 1.4 | -6% | 0.18 |
| Public data only: follow the 2-year | -4 | -0.2 | -0.2 | | 1.00 |
| Trend: follow the last month (reference) | -23 | -1.0 | -1.1 | | |
| With look-ahead (reference only) | +48 | 2.1 | 1.6 | | |
| Benchmark: always short | -26 | -1.1 | -1.2 | | |

Counted over all meetings since the 1990s, with no hindsight about where to start, the main strategy makes
+7bp a trade (t 0.4).

What to take from it, read the way a trading desk would:
- **The edge is small next to the noise.** +45bp of price is about 4.5bp of yield per trade, against a
  typical swing of about 28bp either way. Right 57% of the time.
- **It is concentrated.** 2008, 2022 and 2023 made more than the whole total; the other 16 years net to a
  small loss. Counting each year once instead of each trade, the t-stat falls from 2.0 to 1.4. Sizing by the
  surprise and trading only policy-type surprises hold up better (t of 2.0 by year, still positive without
  the best three years).
- **Where it starts is itself hindsight.** The research found the effect starts around 2008, and the backtest
  starts there. Counted from the 1990s it is roughly flat. Holm adjusts for the 13 strategies, not for
  choosing the era, the 10-year or the 20-day hold, which came from these same meetings.
- **It is not momentum.** Following the last month's move in the 10-year on the same days loses money, and
  its signal is uncorrelated with the guidance signal.
- **Look-ahead in the signal was worth little.** In-sample +48bp, real time +45bp.
- **It needs the intraday surprise.** Following the 2-year's close-to-close move, which anyone can do with
  FRED, makes nothing.
- **Most of it comes early.** Held 5 or 10 days it is strongest by t-stat (3.0 and 3.4); by 60 days it is
  gone.
- **It is not new.** Hanson and Stein (2015) showed FOMC-day moves in the 2-year carry into distant real
  forward rates through the term premium. A published effect weakening later is one reading of the post-2017
  results.
- **The instrument is a model.** The 10-year zero comes off the fitted Fed curve; the DGS10 version earns
  less (+31bp). A desk would trade Treasury futures, size by DV01 and pay repo.

## The live test

`tpshock live` (part of `make all`) tracks every FOMC decision from December 2026 under rules registered in
[`data/reference/live_plan.json`](data/reference/live_plan.json) on 30 November 2026, before the first live
meeting. The file's git history shows when it was written and any change since. The dashboard's Live page
shows:

- **What one meeting can tell you.** For a typical guidance surprise (about 2bp), the 20-day term premium
  move averages a few bp, with 90% of past outcomes spread over roughly ±50bp.
- **Two cones** for the cumulative live P&L: where it should land if the backtest's edge is real, and if
  there is none. At this edge about 150 trades, roughly 20 years at the Fed's 7 decisions a year in 2027, are
  needed before a live result could reach t = 2. The registered failure rule is checkable much sooner.
- **Every live decision**, with the market's moves on the day. Positions and P&L fill in once the official
  30-minute surprise is published, about two months after each meeting. Hand-entered provisional surprises
  (`data/reference/live_surprises.csv`) are shown, labelled, and never counted.

## When does it work?

`tpshock conditions` (also part of `make all`) splits the effect and the trade by seven conditions known before each
meeting: the Fed adding duration or not, rates near zero or not, a hiking cycle, the term premium and inflation
compensation above or below their own history's median, bond volatility, and the size of the surprise. Every
threshold uses only data up to the day before the meeting. Differences are tested with an interaction term, then
Holm-adjusted across the seven splits.

Since 2008 (term premium response per 10bp guidance surprise over 20 days; main strategy, bp per trade):

| Bond volatility at the meeting | Meetings | Term premium | Trade |
|---|---|---|---|
| Calmest third | 43 | -10bp | -7 |
| Middle third | 57 | +5bp | +2 |
| Most volatile third | 61 | +25bp | +133 |

- **Volatility is the only split that clears the bar** (adjusted p below 0.01 for the response). It holds in
  2008-2016 and, more weakly, from 2017 on, and rises step by step across the thirds.
- **It explains the weak stretch after 2017.** All the meetings from 2016 to 2019 came in calm markets.
- **The other splits don't clear the bar** (QE, the zero bound, hiking cycles, term premium level, inflation
  compensation, surprise size).
- **Cautions.** Volatile meetings since 2008 come mostly from two stretches (2008-11 and 2022-24), so this rests on
  a couple of episodes. They overlap with the zero bound and QE, so this says when it worked, not why. And the
  split was found by looking; it is registered as a separate live test.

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
- Hanson, S. and Stein, J. (2015). Monetary policy and long-term real rates. *Journal of Financial Economics* 115(3).
- Bailey, D. and Lopez de Prado, M. (2014). The deflated Sharpe ratio. *Journal of Portfolio Management* 40(5).
- Jorda, O. (2005). Estimation and inference of impulse responses by local projections. *American Economic Review* 95(1).
- Nakamura, E. and Steinsson, J. (2018). High-frequency identification of monetary non-neutrality. *Quarterly Journal of Economics* 133(3).

## License

Code under MIT. Data belongs to its providers under their terms.
