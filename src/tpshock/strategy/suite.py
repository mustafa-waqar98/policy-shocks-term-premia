"""The strategy suite: every strategy tested, fixed in advance, reported whether it works or not.

Rules of the game (the no-look-ahead checklist the dashboard prints):
  1. Signals use only what was known at the meeting-day close: the 30-minute surprises (realtime.py,
     re-estimated each meeting on past meetings only), the day's closing yields, and slow data with a
     publication lag (Fed holdings: the month-end two months before the meeting).
  2. Entry at the meeting-day close (or later), never before.
  3. Any scaling or threshold is estimated on past meetings only (expanding windows).
  4. Returns are excess returns over the T-bill, net of a cost on every trade.
  5. One position at a time per strategy.
  6. Parameters were set before running: 20-day hold (the peak of the published response), 0.25bp of
     yield per side, 60-day volatility window. The walk-forward strategy is the only one that chooses a
     parameter, and it chooses from past trades only.
  7. Every strategy below is reported. The family is corrected for multiple testing (Holm on
     permutation p-values, and a deflated Sharpe ratio).
  8. The real out-of-sample test is meetings after the research was done (LIVE_FROM on).

P&L is in bp of price per trade on one unit of the instrument (see returns.py).
"""

from dataclasses import dataclass, field
from statistics import NormalDist

import numpy as np
import pandas as pd

from tpshock.strategy.returns import DURATION, instrument_returns

_N = NormalDist()


def skew(x) -> float:
    x = np.asarray(x, float)
    d = x - x.mean()
    m2 = (d ** 2).mean()
    return float((d ** 3).mean() / m2 ** 1.5) if m2 > 0 else 0.0


def kurtosis(x, fisher: bool = True) -> float:
    """Sample kurtosis (biased, like scipy's default). fisher=False gives 3 for a normal."""
    x = np.asarray(x, float)
    d = x - x.mean()
    m2 = (d ** 2).mean()
    k = float((d ** 4).mean() / m2 ** 2) if m2 > 0 else 3.0
    return k - 3 if fisher else k

HORIZONS = (5, 10, 20, 40, 60)
HOLD = 20
COST = 0.25
VOL_WINDOW = 60
LIVE_FROM = "2026-12-01"
INSTRUMENTS = ("zero10", "ust10")
PERIODS = {"Before 2008": ("1990", "2007"), "2008-2016": ("2008", "2016"), "2017 on": ("2017", "2100"),
           "2008 on": ("2008", "2100"), "All meetings": ("1990", "2100"),
           "Live (after the research)": (LIVE_FROM, "2100")}


@dataclass
class Strategy:
    key: str
    name: str
    idea: str
    signal: callable                 # ev -> Series of positions (+ long bonds, - short)
    hold: int | str = HOLD           # days, "fade" (20 then reversed to 60) or "walk" (walk-forward)
    family: bool = True              # counts toward the multiple-testing correction
    expect: str = "works"            # what we expected before running: "works", "fails" (a contrast)
    tags: list = field(default_factory=list)


def _sgn(x):
    return -np.sign(x).fillna(0.0)


STRATEGIES = [
    Strategy("rt_sign", "Guidance surprise", "Short bonds after a hawkish guidance surprise, long after a dovish "
             "one, sized equally. The pre-registered main strategy.", lambda e: _sgn(e.path_rt), tags=["main"]),
    Strategy("rt_sized", "Guidance surprise, sized", "Same, but the position scales with the surprise, in units "
             "of the average past surprise (capped at 3).",
             lambda e: (-e.path_rt / e.path_rt.abs().expanding().mean().shift(1).bfill()).clip(-3, 3).fillna(0)),
    Strategy("raw_sign", "Raw futures surprise (no model)", "The 1-year-ahead futures surprise minus the part "
             "explained by today's rate surprise. No factor model at all.", lambda e: _sgn(e.path_raw)),
    Strategy("policy_only", "Policy-type surprises only", "Trade only when stocks moved against rates in the "
             "window: a genuine tightening or easing, not good news about the economy.",
             lambda e: _sgn(e.path_rt).where(np.sign(e.path_rt) * np.sign(e.stocks) < 0, 0.0)),
    Strategy("info_only", "Information-type surprises only", "Trade only when stocks moved with rates. Expected "
             "to be weaker: a contrast for the one above.",
             lambda e: _sgn(e.path_rt).where(np.sign(e.path_rt) * np.sign(e.stocks) > 0, 0.0), expect="fails"),
    Strategy("under", "10-year underreacted", "Trade only when the 10-year futures moved less than usual in the "
             "window for a surprise that size: the market hasn't caught up.",
             lambda e: _sgn(e.path_rt).where(e.underreact.fillna(False).astype(bool), 0.0)),
    Strategy("over", "10-year overreacted", "Trade only when the 10-year moved more than usual. Expected to be "
             "weaker: a contrast for the one above.",
             lambda e: _sgn(e.path_rt).where(~e.underreact.fillna(True).astype(bool), 0.0), expect="fails"),
    Strategy("vol_scaled", "Guidance surprise, volatility-scaled", "Smaller positions when bonds have been "
             "volatile over the past 60 days, larger when calm (scaled to an average size of 1).",
             lambda e: _sgn(e.path_rt) * (1 / e.vol60) / (1 / e.vol60).expanding().mean().shift(1).bfill()),
    Strategy("bs_regime", "Only when the Fed holds lots of duration", "Trade only when the Fed's share of "
             "Treasury duration (two months earlier) is above its past median. Tests the balance-sheet story.",
             lambda e: _sgn(e.path_rt).where(e.fed_share > e.fed_share.expanding().median().shift(1), 0.0)),
    Strategy("fade", "Ride 20 days, then fade", "The response peaks around day 20 and fades by day 60, so hold "
             "the trade 20 days, then flip it until day 60.", lambda e: _sgn(e.path_rt), hold="fade"),
    Strategy("walk", "Walk-forward holding period", "At each meeting, hold for whichever of 5, 10, 20 or 40 days "
             "worked best on trades that had already finished.", lambda e: _sgn(e.path_rt), hold="walk"),
    Strategy("target_fade", "Today's-rate surprise, faded", "Long bonds after a hawkish surprise in today's rate "
             "decision, which lowered the term premium on the day. Exploratory.", lambda e: np.sign(e.target_rt)
             .fillna(0.0)),
    Strategy("fred_2y", "Public data only: follow the 2-year", "No intraday data: follow the 2-year yield's "
             "move on the meeting day (FRED).", lambda e: _sgn(e.d2y.where(e.d2y != 0))),
    Strategy("lookahead", "With look-ahead (for reference)", "The guidance surprise from the full-sample factor "
             "model, which uses future meetings. Shows how much the look-ahead was worth.",
             lambda e: _sgn(e.path), family=False),
    Strategy("trend", "Trend: follow the last month (reference)", "Short bonds if the 10-year yield rose over the "
             "20 days before the meeting, long if it fell. Checks the guidance signal isn't just momentum.",
             lambda e: _sgn(e.trend20.where(e.trend20 != 0)), family=False),
    Strategy("always_short", "Benchmark: always short", "Short bonds after every meeting regardless.",
             lambda e: pd.Series(-1.0, index=e.index), family=False),
]
BLEND = ["rt_sign", "raw_sign", "policy_only", "under", "vol_scaled", "bs_regime", "fade", "walk"]


# ---- inputs ---------------------------------------------------------------------------------

def build_events(panel: pd.DataFrame, shocks: pd.DataFrame, rt: pd.DataFrame, supply: pd.DataFrame | None):
    """One row per announcement day with everything known at its close, and forward returns."""
    idx = panel.index
    day = shocks.index.normalize()
    pos = idx.searchsorted(day)
    ok = (pos >= VOL_WINDOW) & (pos < len(idx))
    ev = pd.DataFrame({"pos": pos[ok], "path": shocks.path.to_numpy()[ok] * 100}, index=day[ok])
    rt = rt.copy()
    rt.index = rt.index.normalize()
    ev = ev.join(rt[~rt.index.duplicated(keep="last")])
    ev = ev[~ev.index.duplicated(keep="last")]
    y2 = panel["DGS2"] if "DGS2" in panel else panel["y24"]
    p = ev.pos.to_numpy()
    ev["d2y"] = (y2.to_numpy()[p] - y2.to_numpy()[p - 1]) * 100
    dy = panel.y120.diff().to_numpy() * 100
    ev["vol60"] = [np.nanstd(dy[i - VOL_WINDOW:i]) for i in p]          # bp/day over the 60 days BEFORE the day
    y10 = panel.y120.to_numpy()
    ev["trend20"] = (y10[p] - y10[p - 20]) * 100                          # bp, known at the meeting-day close
    if supply is not None and "fed_share_of_duration" in supply:
        fs = supply.fed_share_of_duration.dropna()
        ev["fed_share"] = [fs[fs.index < (d.to_period("M") - 1).to_timestamp()].iloc[-1]
                           if (fs.index < (d.to_period("M") - 1).to_timestamp()).any() else np.nan for d in ev.index]
    else:
        ev["fed_share"] = np.nan
    return ev


def forward_returns(panel: pd.DataFrame, ev: pd.DataFrame) -> dict:
    """R[inst][h] = excess return from the entry close over h days (NaN where the data runs out);
    plus R[inst]["fade"] = return over days 20 to 60."""
    n = len(panel)
    out = {inst: {} for inst in INSTRUMENTS}
    p = ev.pos.to_numpy()
    for h in HORIZONS:
        ok = p + h < n
        r = instrument_returns(panel, p[ok], h)
        for inst in INSTRUMENTS:
            full = np.full(len(p), np.nan)
            full[ok] = r[inst]
            out[inst][h] = full
    ok = p + 60 < n
    a = instrument_returns(panel, p[ok], 20)
    b = instrument_returns(panel, p[ok] + 20, 40)
    for inst in INSTRUMENTS:
        full = np.full(len(p), np.nan)
        full[ok] = a[inst] - b[inst]          # long the trade 20 days, then the opposite to day 60
        out[inst]["fade"] = full
    return out


# ---- running a strategy -----------------------------------------------------------------------

def _hold_days(h):
    return 60 if h == "fade" else h


def run(st: Strategy, ev: pd.DataFrame, R: dict, cost: float = COST) -> pd.DataFrame:
    sig = st.signal(ev).reindex(ev.index).fillna(0.0).to_numpy(float)
    p = ev.pos.to_numpy()
    rows, last_exit = [], -1
    past = []                               # (exit_pos, {h: pnl}) for walk-forward
    for i in range(len(ev)):
        if sig[i] == 0 or p[i] <= last_exit:
            continue
        if st.hold == "walk":
            done = [d for e_pos, d in past if e_pos < p[i]]
            h = 20
            if len(done) >= 20:
                means = {hh: np.nanmean([d[hh] for d in done]) for hh in (5, 10, 20, 40)}
                h = max(means, key=means.get)
            key = h
        else:
            key = st.hold
            h = _hold_days(st.hold)
        r = {inst: R[inst][key][i] for inst in INSTRUMENTS}
        if not np.isfinite(r["zero10"]):
            continue
        cost_mult = 2 if st.hold == "fade" else 1           # the fade trades twice
        pnl = {inst: sig[i] * r[inst] - cost_mult * 2 * cost * DURATION[inst] * abs(sig[i]) for inst in INSTRUMENTS}
        rows.append({"date": ev.index[i], "signal": sig[i], "hold": h, **{f"ret_{k}": v for k, v in r.items()},
                     **pnl})
        last_exit = p[i] + h
        past.append((p[i] + 40, {hh: np.sign(sig[i]) * R["zero10"][hh][i] for hh in (5, 10, 20, 40)}))
    return pd.DataFrame(rows).set_index("date") if rows else pd.DataFrame()


def run_blend(trades: dict, ev: pd.DataFrame, inst: str) -> pd.Series:
    """Equal-weight blend: at each meeting, the average P&L across the component strategies
    (a component that didn't trade that meeting contributes zero)."""
    cols = [trades[k][inst].reindex(ev.index) for k in BLEND if k in trades and not trades[k].empty]
    m = pd.concat(cols, axis=1)
    live = m.notna().any(axis=1)
    return m.fillna(0.0).mean(axis=1)[live]


# ---- statistics -------------------------------------------------------------------------------

def stats(pnl: pd.Series) -> dict:
    pnl = pnl.dropna()
    n = len(pnl)
    if n < 3:
        return {"trades": n}
    sd = pnl.std()
    years = max((pnl.index[-1] - pnl.index[0]).days / 365.25, 0.25)
    cum = pnl.cumsum()
    yearly = pnl.groupby(pnl.index.year).sum()
    t_year = (yearly.mean() / yearly.std() * np.sqrt(len(yearly))) if len(yearly) >= 4 and yearly.std() > 0 \
        else np.nan
    best3 = yearly.nlargest(3)
    rest = pnl[~pnl.index.year.isin(best3.index)]
    return {"trades": n, "mean_bp": pnl.mean(), "t": pnl.mean() / sd * np.sqrt(n), "hit": (pnl > 0).mean(),
            "t_year": t_year, "years": len(yearly), "best3_years": ",".join(str(y) for y in sorted(best3.index)),
            "best3_bp": best3.sum(), "rest_bp": rest.sum(), "rest_trades": len(rest),
            "sharpe": pnl.mean() / sd * np.sqrt(n / years), "sr_trade": pnl.mean() / sd,
            "skew": float(skew(pnl)), "kurt": float(kurtosis(pnl, fisher=False)), "total_bp": cum.iloc[-1],
            "max_dd_bp": (cum - cum.cummax()).min(), "worst_bp": pnl.min()}


def permutation_p(trades: pd.DataFrame, inst: str = "zero10", n_perm: int = 10000, seed: int = 0,
                  cost: float = COST) -> tuple[float, np.ndarray]:
    """Shuffle which trades got which position, keeping each trade's return: how often does a random
    assignment do as well? Keeps the strategy's mix of long and short and sizes, so a strategy can't pass
    just by being short in a selloff. One-sided p-value and the null distribution of mean P&L."""
    s = trades.signal.to_numpy()
    r = trades[f"ret_{inst}"].to_numpy()
    c = trades[inst].to_numpy() - s * r                 # the cost part, unchanged by shuffling
    actual = np.mean(s * r + c)
    rng = np.random.default_rng(seed)
    perm = np.array([np.mean(rng.permutation(s) * r + c) for _ in range(n_perm)])
    return float((np.sum(perm >= actual) + 1) / (n_perm + 1)), perm


def holm(pvals: dict) -> dict:
    keys = sorted(pvals, key=pvals.get)
    m, out, running = len(keys), {}, 0.0
    for k, key in enumerate(keys):
        running = max(running, min(1.0, (m - k) * pvals[key]))
        out[key] = running
    return out


def deflated_sharpe(sr: float, n: int, sk: float, ku: float, sr_trials: np.ndarray) -> float:
    """Bailey and Lopez de Prado (2014): probability the true per-trade Sharpe is above what the best of
    N strategies would show by luck alone."""
    N = max(len(sr_trials), 2)
    v = np.var(sr_trials, ddof=1)
    g = 0.5772156649
    sr0 = np.sqrt(v) * ((1 - g) * _N.inv_cdf(1 - 1 / N) + g * _N.inv_cdf(1 - 1 / (N * np.e)))
    denom = np.sqrt(max(1 - sk * sr + (ku - 1) / 4 * sr ** 2, 1e-9))
    return float(_N.cdf((sr - sr0) * np.sqrt(n - 1) / denom))


def evaluate(panel, shocks, rt, supply, cost: float = COST, n_perm: int = 10000, start: str = "2008"):
    """Run everything. Returns (summary rows, trades by strategy, permutation nulls, events)."""
    ev = build_events(panel, shocks, rt, supply)
    R = forward_returns(panel, ev)
    trades = {st.key: run(st, ev, R, cost) for st in STRATEGIES}
    blend = {inst: run_blend(trades, ev, inst) for inst in INSTRUMENTS}
    rows, nulls = [], {}
    meta = {st.key: st for st in STRATEGIES}
    for key, tr in list(trades.items()) + [("blend", None)]:
        for inst in INSTRUMENTS:
            series = blend[inst] if key == "blend" else (tr[inst] if not tr.empty else pd.Series(dtype=float))
            for pname, (a, b) in PERIODS.items():
                st_ = stats(series.loc[a:b])
                if st_["trades"]:
                    if "mean_bp" in st_:
                        st_["mean_yield_bp"] = st_["mean_bp"] / DURATION[inst]    # bp of yield, roughly
                        st_["sd_yield_bp"] = series.loc[a:b].std() / DURATION[inst]
                    rows.append({"key": key, "instrument": inst, "period": pname, **st_})
        if key != "blend" and not tr.empty:
            post = tr.loc[start:]
            if len(post) >= 10:
                p, null = permutation_p(post, "zero10", n_perm=n_perm)
                nulls[key] = {"p": p, "null": null}
    summ = pd.DataFrame(rows)
    fam = [k for k, st in meta.items() if st.family and k in nulls]
    hp = holm({k: nulls[k]["p"] for k in fam})
    main = summ[(summ.instrument == "zero10") & (summ.period == "2008 on")].set_index("key")
    srs = main.loc[[k for k in fam if k in main.index], "sr_trade"].to_numpy()
    extra = {}
    for k in main.index:
        r = main.loc[k]
        extra[k] = {"perm_p": nulls.get(k, {}).get("p", np.nan), "holm_p": hp.get(k, np.nan),
                    "dsr": deflated_sharpe(r["sr_trade"], int(r["trades"]), r["skew"], r["kurt"], srs)
                    if k in fam or k == "blend" else np.nan}
    summ = summ.merge(pd.DataFrame(extra).T.rename_axis("key").reset_index(), on="key", how="left")
    return summ, trades, blend, nulls, ev
