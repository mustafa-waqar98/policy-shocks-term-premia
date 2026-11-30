"""Run the FOMC trading tests and print the results.

    PYTHONPATH=src python -m tpshock.strategy                 # the full suite: 15 strategies, real-time signals
    PYTHONPATH=src python -m tpshock.strategy --perm 2000     # fewer shuffles, faster (p-values move a little)
    PYTHONPATH=src python -m tpshock.strategy --simple        # the first, simpler backtest (in-sample signals)
    PYTHONPATH=src python -m tpshock.strategy --simple --hold 10 --cost 0.5 --delay 1

Needs the project's data (run `make all` first). The suite writes:
    data/processed/strategy_suite.csv          every strategy x instrument x period, with p-values
    data/processed/strategy_suite_trades.csv   every trade
    data/processed/signals_realtime.csv        the signals as they would have looked at each meeting
    data/processed/strategy_meta.json          extra numbers the dashboard reads
The simple version writes strategy_summary.csv, strategy_trades.csv and strategy_pnl.png.
"""

import argparse

import pandas as pd

from tpshock import config
from tpshock.data import fred
from tpshock.strategy import backtest as bt

P = config.PROCESSED
SHOW = ["Guidance surprise, sign", "Guidance surprise, sized", "Guidance surprise, 3bp+ only",
        "FRED only: follow the 2y on the day", "FRED only, 2y moved 3bp+", "Target fade (exploratory)",
        "Benchmark: always short"]
INST_NAMES = {"zero10": "10y zero (model curve)", "ust10": "10y Treasury (DGS10)", "curve": "5s10s curve"}


def load_panel() -> pd.DataFrame:
    acm = pd.read_csv(P / "acm_daily.csv", index_col=0, parse_dates=True)
    panel = acm[[c for c in ["y24", "y36", "y60", "y84", "y120"] if c in acm]].copy()
    panel["bill"] = fred.tbill_cc().reindex(panel.index).ffill()
    for s in ("DGS10", "DGS2"):
        try:
            panel[s] = fred.load(s).reindex(panel.index).ffill(limit=5)
        except FileNotFoundError:
            pass
    return panel.loc["1990":].dropna(subset=["y120", "bill"])


def show(title, df, cols, fmt):
    print(f"\n{title}")
    print(df[cols].to_string(index=False, formatters=fmt))


def chart(trades, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from tpshock.site.theme import LIGHT as T
    lines = [("Guidance surprise, sign", T["accent"], 2.4), ("FRED only: follow the 2y on the day", T["second"], 2.0),
             ("Benchmark: always short", T["muted"], 1.6)]
    fig, ax = plt.subplots(figsize=(10, 4.8), dpi=150)
    fig.patch.set_facecolor(T["surface"])
    ax.set_facecolor(T["surface"])
    for name, colour, w in lines:
        t = trades[(trades.rule == name)].loc["2008":]
        cum = t.zero10.cumsum() / 100
        ax.step(cum.index, cum.values, where="post", color=colour, lw=w)
        ax.annotate(f"{name}  {cum.iloc[-1]:+.0f}%", (cum.index[-1], cum.iloc[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=9, color=T["ink"])
    ax.axhline(0, color=T["axis"], lw=1)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(T["axis"])
    ax.grid(axis="y", color=T["grid"], lw=0.8)
    ax.tick_params(colors=T["muted"], labelsize=9, length=0)
    ax.set_ylabel("cumulative excess return, % of notional", color=T["ink2"], fontsize=9)
    ax.set_title("Trading the 10-year after each FOMC meeting, held 20 days, net of costs",
                 loc="left", fontsize=12, color=T["ink"], pad=12)
    fig.text(0.01, 0.01, "Each step is one trade on a 10-year zero, entered at the meeting-day close. "
             "Same meetings the effect was found on, so in-sample.", fontsize=8, color=T["muted"])
    last = trades.exit.max()
    ax.set_xticks([pd.Timestamp(f"{y}-01-01") for y in range(2008, last.year + 1, 2)])
    ax.set_xticklabels([str(y) for y in range(2008, last.year + 1, 2)])
    ax.set_xlim(pd.Timestamp("2007-09-01"), last + pd.Timedelta(days=1900))
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, facecolor=fig.get_facecolor())
    plt.close(fig)


def suite_report(n_perm):
    from tpshock import pipeline
    from tpshock.strategy import suite
    pipeline.strategies(n_perm=n_perm)
    s = pd.read_csv(P / "strategy_suite.csv")
    pd.set_option("display.width", 200)
    fmt = {"mean_bp": "{:+.1f}".format, "t": "{:+.2f}".format, "hit": "{:.0%}".format,
           "sharpe": "{:.2f}".format, "max_dd_bp": "{:.0f}".format, "perm_p": "{:.3f}".format,
           "holm_p": "{:.3f}".format, "dsr": "{:.2f}".format}
    cols = ["name", "trades", "mean_bp", "t", "hit", "sharpe", "max_dd_bp", "perm_p", "holm_p", "dsr"]
    order = [st.key for st in suite.STRATEGIES] + ["blend"]
    print(f"FOMC trading suite. Signals use only information available at each meeting. Hold "
          f"{suite.HOLD} days unless the strategy says otherwise, cost {suite.COST}bp of yield per side, "
          f"{n_perm:,} shuffles per permutation test. P&L in bp of price per trade.")
    for inst, iname in [("zero10", "10y zero (model curve)"), ("ust10", "10y Treasury (DGS10)")]:
        for period in ["2008 on", "2008-2016", "2017 on", "Before 2008", "Live (after the research)"]:
            d = s[(s.instrument == inst) & (s.period == period)]
            if d.empty:
                continue
            d = d.set_index("key").reindex([k for k in order if k in set(d.key)]).reset_index()
            show(f"== {iname} | {period}", d, [c for c in cols if c in d], fmt)
    print("\nperm_p: share of random shuffles of the same signals that did as well. holm_p: perm_p after "
          "adjusting for testing 13 ideas at once (below 0.05 is the bar). dsr: probability the true Sharpe "
          "is above zero after allowing for the number of tries, skew and fat tails.")
    print(f"\nWrote the suite files to {P}. The dashboard section 'Can you trade it?' draws them.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--simple", action="store_true", help="run the first, simpler backtest instead of the suite")
    ap.add_argument("--perm", type=int, default=10000, help="shuffles per permutation test (default 10000)")
    ap.add_argument("--hold", type=int, default=20, help="--simple only: trading days to hold (default 20)")
    ap.add_argument("--cost", type=float, default=0.25, help="--simple only: cost per side in bp of yield")
    ap.add_argument("--delay", type=int, default=0, help="--simple only: enter this many days after the meeting")
    a = ap.parse_args()
    if not a.simple:
        suite_report(a.perm)
        return

    panel = load_panel()
    shocks = pd.read_csv(P / "shocks.csv", index_col=0, parse_dates=True)
    ev = bt.events(shocks, panel)
    summ, trades = bt.summary(ev, panel, h=a.hold, delay=a.delay, cost_bp=a.cost)
    summ.round(4).to_csv(P / "strategy_summary.csv", index=False)
    num = trades.select_dtypes("number").columns
    trades.assign(**{c: trades[c].round(3) for c in num}).to_csv(P / "strategy_trades.csv")

    pd.set_option("display.width", 200)
    fmt = {"mean_bp": "{:+.1f}".format, "t": "{:+.2f}".format, "hit": "{:.0%}".format, "sharpe": "{:.2f}".format,
           "total_bp": "{:+.0f}".format, "max_drawdown_bp": "{:.0f}".format, "worst_bp": "{:.0f}".format}
    cols = ["rule", "trades", "mean_bp", "t", "hit", "sharpe", "max_drawdown_bp"]
    reg = bt.excess_return_regression(ev, panel)
    show("== Do surprises predict excess returns? Regression from the meeting-day close, 2008 on "
         "(bp of price per 10bp guidance surprise)", reg, list(reg.columns),
         {c: "{:+.1f}".format for c in reg.columns if c.endswith("_bp")} |
         {c: "{:+.2f}".format for c in reg.columns if c.endswith("_t")})
    print()
    print(f"FOMC trades, held {a.hold} days, entered {a.delay} day(s) after the meeting-day close, "
          f"cost {a.cost}bp of yield per side. P&L in bp of price per trade.")
    for inst, iname in INST_NAMES.items():
        for period in ["2008 on", "2008-2016", "2017 on", "1990-2007 (effect absent)",
                       "After the research (Dec 2026 on)"]:
            d = summ[(summ.instrument == inst) & (summ.period == period)]
            if not d.empty:
                d = d.set_index("rule").reindex([r for r in SHOW if r in set(d.rule)]).reset_index()
                show(f"== {iname} | {period}", d, cols, fmt)

    show("== Holding period (guidance sign rule, 10y zero, 2008 on)", bt.holding_table(ev, panel, cost_bp=a.cost),
         ["hold_days", "trades", "mean_bp", "t", "hit", "sharpe"], fmt)
    show("== Entering late (guidance sign rule, 10y zero, 2008 on)", bt.entry_delay_table(ev, panel, h=a.hold,
         cost_bp=a.cost), ["entry", "trades", "mean_bp", "t", "hit", "sharpe"], fmt)
    pl = bt.placebo(ev, panel, h=a.hold, cost_bp=a.cost)
    print("\n== Placebo: the FRED-only rule on ordinary days with no meeting nearby (2008 on)")
    for k, st in pl.items():
        print(f"  {INST_NAMES[k]:24s} trades {st['trades']}, mean {st['mean_bp']:+.1f}bp, t {st['t']:+.2f}, "
              f"hit {st['hit']:.0%}")
    yr = bt.per_year(trades, "Guidance surprise, sign")
    print("\n== Guidance sign rule by year, 10y zero, bp")
    print("  " + "  ".join(f"{y}: {v:+.0f}" for y, v in yr.loc[2008:].items()))
    print(f"\n  Positive years since 2008: {int((yr.loc[2008:] > 0).sum())} of {int(yr.loc[2008:].size)}")

    chart(trades, P / "strategy_pnl.png")
    print(f"\nWrote {P / 'strategy_summary.csv'}, {P / 'strategy_trades.csv'} and {P / 'strategy_pnl.png'}")
    print("Read the README section 'Can you trade it?' before taking any of this at face value.")


if __name__ == "__main__":
    main()
