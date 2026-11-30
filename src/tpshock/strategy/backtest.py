"""Event-driven backtests: one trade per FOMC announcement, entered at a close, held h days.

What makes these honest (or at least not dishonest):
  - returns are excess returns over the T-bill, so carry and roll-down are already netted out
  - every rule uses only what was known at the entry close (see rules.py)
  - transaction costs are charged on every trade, in yield terms times the instrument's duration
  - one position at a time: a new meeting is skipped while a trade is still open, so clustered
    emergency announcements (2008, March 2020) don't stack up
  - results are split by period. 1990-2007 is where the effect wasn't found, so the rules should
    fail there. 2008-2016 and 2017 on test stability, but the whole 2008-on sample is where the
    effect was found, so neither half is truly out of sample. Only meetings after the research
    (December 2026 on) are, and that row fills in as they happen.
"""

import numpy as np
import pandas as pd

from tpshock.strategy.returns import DURATION, YEAR, instrument_returns
from tpshock.strategy.rules import RULES, fred_2y

PERIODS = {
    "1990-2007 (effect absent)": ("1990", "2007"),
    "2008-2016": ("2008", "2016"),
    "2017 on": ("2017", "2100"),
    "2008 on": ("2008", "2100"),
    "After the research (Dec 2026 on)": ("2026-12-01", "2100"),
}


def events(shocks: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    """One row per announcement: entry position in the panel and what was known at that close."""
    idx = panel.index
    pos = idx.searchsorted(shocks.index.normalize())
    ok = (pos >= 1) & (pos < len(idx))
    s, pos = shocks[ok], pos[ok]
    y2 = panel["DGS2"] if "DGS2" in panel else panel["y24"]
    ev = pd.DataFrame({"pos": pos, "path": s.path.to_numpy() * 100, "target": s.target.to_numpy() * 100,
                       "d2y": (y2.to_numpy()[pos] - y2.to_numpy()[pos - 1]) * 100},
                      index=s.index.normalize())
    return ev[~ev.index.duplicated()]


def run(rule, ev: pd.DataFrame, panel: pd.DataFrame, h: int = 20, delay: int = 0, cost_bp: float = 0.25,
        one_at_a_time: bool = True) -> pd.DataFrame:
    """Trades for one rule. P&L in bp of price per unit, net of a round-trip cost of 2 x cost_bp
    of yield times the instrument's duration."""
    sig = rule(ev).fillna(0.0)
    entry = ev.pos.to_numpy() + delay
    live = (sig.to_numpy() != 0) & (entry + h < len(panel))
    keep, last_exit = [], -1
    for i in np.flatnonzero(live):
        if one_at_a_time and entry[i] <= last_exit:
            continue
        keep.append(i)
        last_exit = entry[i] + h
    keep = np.array(keep, dtype=int)
    if keep.size == 0:
        return pd.DataFrame()
    start = entry[keep]
    rets = instrument_returns(panel, start, h)
    s = sig.to_numpy()[keep]
    out = pd.DataFrame({"signal": s, "entry": panel.index[start], "exit": panel.index[start + h],
                        "path": ev.path.to_numpy()[keep], "d2y": ev.d2y.to_numpy()[keep]},
                       index=ev.index[keep])
    for name, r in rets.items():
        out[name] = s * r - 2 * cost_bp * DURATION[name] * np.abs(s)
    return out


def stats(pnl: pd.Series) -> dict:
    pnl = pnl.dropna()
    n = len(pnl)
    if n < 2:
        return {"trades": n}
    years = max((pnl.index[-1] - pnl.index[0]).days / 365.25, 1 / 12)
    cum = pnl.cumsum()
    sd = pnl.std()
    return {"trades": n, "mean_bp": pnl.mean(), "t": pnl.mean() / sd * np.sqrt(n) if sd > 0 else np.nan,
            "hit": (pnl > 0).mean(), "sharpe": pnl.mean() / sd * np.sqrt(n / years) if sd > 0 else np.nan,
            "total_bp": cum.iloc[-1], "max_drawdown_bp": (cum - cum.cummax()).min(), "worst_bp": pnl.min()}


def summary(ev: pd.DataFrame, panel: pd.DataFrame, h: int = 20, delay: int = 0, cost_bp: float = 0.25,
            instruments=("zero10", "ust10", "curve")) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stats for every rule x instrument x period, and the full trade list."""
    rows, trades = [], []
    for rname, rule in RULES.items():
        tr = run(rule, ev, panel, h=h, delay=delay, cost_bp=cost_bp)
        if tr.empty:
            continue
        trades.append(tr.assign(rule=rname))
        for inst in instruments:
            if inst not in tr:
                continue
            for pname, (a, b) in PERIODS.items():
                st = stats(tr.loc[a:b, inst])
                if st["trades"]:
                    rows.append({"rule": rname, "instrument": inst, "period": pname, **st})
    return pd.DataFrame(rows), pd.concat(trades) if trades else pd.DataFrame()


def placebo(ev: pd.DataFrame, panel: pd.DataFrame, h: int = 20, cost_bp: float = 0.25, gap: int = 30,
            start: str = "2008") -> dict:
    """The FRED-only rule on ordinary days: entry days that aren't within two days after a meeting and
    whose holding window contains no meeting, spaced at least `gap` trading days apart. If following
    the 2-year works just as well on ordinary days, the meeting isn't what drives it."""
    idx = panel.index
    meet = np.zeros(len(idx), bool)
    for p in ev.pos:
        meet[max(0, p - h):p + 3] = True
    cand, last = [], -gap
    for i in range(max(idx.searchsorted(pd.Timestamp(start)), 1), len(idx) - h - 1):
        if not meet[i] and i - last >= gap:
            cand.append(i)
            last = i
    y2 = panel["DGS2"] if "DGS2" in panel else panel["y24"]
    pv = pd.DataFrame({"pos": cand, "path": 0.0, "target": 0.0,
                       "d2y": [(y2.iloc[i] - y2.iloc[i - 1]) * 100 for i in cand]}, index=idx[cand])
    tr = run(fred_2y, pv, panel, h=h, cost_bp=cost_bp, one_at_a_time=False)
    return {k: stats(tr[k]) for k in ("zero10", "ust10") if k in tr}


def entry_delay_table(ev, panel, rule_name="Guidance surprise, sign", h=20, cost_bp=0.25, start="2008"):
    """How much is lost by entering one or two days late."""
    out = []
    for delay in (0, 1, 2, 5):
        tr = run(RULES[rule_name], ev, panel, h=h, delay=delay, cost_bp=cost_bp).loc[start:]
        out.append({"entry": "meeting-day close" if delay == 0 else f"{delay} day(s) later", **stats(tr.zero10)})
    return pd.DataFrame(out)


def holding_table(ev, panel, rule_name="Guidance surprise, sign", cost_bp=0.25, start="2008"):
    out = []
    for h in (5, 10, 20, 40, 60):
        tr = run(RULES[rule_name], ev, panel, h=h, cost_bp=cost_bp).loc[start:]
        out.append({"hold_days": h, **stats(tr.zero10)})
    return pd.DataFrame(out)


def excess_return_regression(ev, panel, start="2008", horizons=(5, 10, 20, 40, 60)) -> pd.DataFrame:
    """The professor's test: regress the excess return from the meeting-day close on the surprises,
    every meeting, no costs. Coefficients in bp of price per 10bp surprise; Newey-West errors."""
    from tpshock.transmission.lp import ols
    e = ev.loc[start:]
    out = []
    for h in horizons:
        ok = e.pos.to_numpy() + h < len(panel)
        rets = instrument_returns(panel, e.pos.to_numpy()[ok], h)
        X = np.column_stack([np.ones(ok.sum()), e.target.to_numpy()[ok] / 10, e.path.to_numpy()[ok] / 10])
        row = {"hold_days": h, "meetings": int(ok.sum())}
        for inst in ("zero10", "ust10"):
            if inst in rets:
                b, se, _ = ols(rets[inst], X, lags=int(np.ceil((h + 1) / 30)))
                row[f"{inst}_bp"], row[f"{inst}_t"] = b[2], b[2] / se[2]
        out.append(row)
    return pd.DataFrame(out)


def per_year(trades: pd.DataFrame, rule_name: str, inst: str = "zero10") -> pd.Series:
    t = trades[trades.rule == rule_name]
    return t[inst].groupby(t.index.year).sum()


__all__ = ["events", "run", "stats", "summary", "placebo", "entry_delay_table", "holding_table", "per_year", "YEAR"]
