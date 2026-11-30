"""When does it work? The guidance effect split by market conditions.

Each FOMC meeting since 2008 is put in one of two states for several conditions (the Fed adding duration or
not, the term premium high or low, and so on). Every state uses only information available at the close
before the meeting: thresholds are medians of the condition's own history up to that day, never of the
full sample. For each condition this measures, in each state:

  * the term premium response: 20-day change in the 10y term premium per 10bp guidance surprise
    (event regression, robust standard errors);
  * the trade: average P&L of the main real-time strategy (tpshock.strategy.suite, key rt_sign).

The difference between states is tested with an interaction term (response) and a Welch t-test (trade),
and the p-values are Holm-adjusted across conditions, since several splits were tried.

Conditions overlap (rates near zero and QE came together in 2009-14), so a difference here is a
description of when it worked, not proof of why.
"""

from __future__ import annotations

from dataclasses import dataclass
from statistics import NormalDist

import numpy as np
import pandas as pd

H = 20            # trading days after the meeting
START = "2008"    # the era where the effect exists
_N = NormalDist()


@dataclass(frozen=True)
class Condition:
    key: str
    name: str        # short row label
    on: str          # label of the 'True' state
    off: str         # label of the 'False' state
    why: str         # one line: why it might matter


CONDITIONS = [
    Condition("qe", "Fed balance sheet", "Adding duration", "Flat or shrinking",
              "If the Fed is absorbing duration, guidance may also signal more or less buying."),
    Condition("zlb", "Policy rate", "Near zero", "Above zero",
              "At zero, guidance is the main tool left, so a guidance surprise carries more news."),
    Condition("hiking", "Rate cycle", "Fed hiking", "Not hiking",
              "In a hiking cycle a hawkish surprise can reprice how far the cycle goes."),
    Condition("tp_high", "Term premium", "Above its median", "Below its median",
              "A high premium may mean investors are already nervous about duration."),
    Condition("infl_high", "Inflation compensation", "Above its median", "Below its median",
              "When inflation worries are high, guidance may move the premium for inflation risk."),
    Condition("vol_high", "Bond volatility", "Volatile", "Calm",
              "In volatile markets a surprise may move risk appetite more."),
    Condition("big", "Size of the surprise", "Big", "Small",
              "Big surprises may be read differently from small ones."),
]


def _expanding_median_before(s: pd.Series) -> pd.Series:
    """Median of everything strictly before each date (no look-ahead)."""
    return s.expanding().median().shift(1)


def states(daily: pd.DataFrame, events: pd.DataFrame, tbill: pd.Series, breakeven: pd.Series | None,
           fed_share: pd.Series | None) -> pd.DataFrame:
    """One row per meeting, one boolean column per condition (NaN where unknown).

    events: indexed by meeting day, with columns pos (position of the meeting day in daily.index),
    path (bp) and path_rt (bp, real-time). Everything is measured at the close before the meeting."""
    idx = daily.index
    prev = idx[events.pos.to_numpy() - 1]
    out = pd.DataFrame(index=events.index)

    # term premium vs the median of its own history up to the day before
    tp = daily.tp120
    out["tp_high"] = (tp > _expanding_median_before(tp)).reindex(prev).to_numpy()

    # bond volatility: 60-day std of daily 10y changes vs its own history's median
    vol = (daily.y120.diff() * 100).rolling(60).std()
    vmed = _expanding_median_before(vol.dropna()).reindex(idx)
    out["vol_high"] = (vol > vmed).where(vol.notna() & vmed.notna()).reindex(prev).to_numpy()

    # policy rate and rate cycle from the 3-month bill
    tb = tbill.reindex(idx).ffill()
    out["zlb"] = (tb < 0.5).reindex(prev).to_numpy()
    out["hiking"] = ((tb - tb.shift(126)) > 0.5).where(tb.shift(126).notna()).reindex(prev).to_numpy()

    # inflation compensation (10y breakeven, from 2003)
    if breakeven is not None and len(breakeven):
        be = breakeven.reindex(idx).ffill(limit=5)
        bmed = _expanding_median_before(be.dropna()).reindex(idx)
        out["infl_high"] = (be > bmed).where(be.notna() & bmed.notna()).reindex(prev).to_numpy()
    else:
        out["infl_high"] = np.nan

    # Fed share of Treasury duration, published with a lag: use the month ending two months before the
    # meeting, and compare with six months earlier
    if fed_share is not None and len(fed_share.dropna()):
        fs = fed_share.dropna()
        qe = []
        for d in events.index:
            known = fs[fs.index < (d.to_period("M") - 1).to_timestamp()]
            qe.append(bool(known.iloc[-1] > known.iloc[-7]) if len(known) >= 7 else np.nan)
        out["qe"] = qe
    else:
        out["qe"] = np.nan

    # size of the real-time surprise vs earlier meetings
    size = events.path_rt.abs()
    out["big"] = (size > _expanding_median_before(size)).where(size.notna())
    return out.astype("object").where(out.notna(), np.nan)


def _ols_hc1(y, X):
    n, k = X.shape
    XtX_inv = np.linalg.inv(X.T @ X)
    b = XtX_inv @ X.T @ y
    e = y - X @ b
    meat = (X * e[:, None] ** 2).T @ X
    V = XtX_inv @ meat @ XtX_inv * n / (n - k)
    return b, np.sqrt(np.diag(V))


def _p(t):
    return 2 * (1 - _N.cdf(abs(t)))


def holm(p: pd.Series) -> pd.Series:
    p = p.dropna()
    order = p.sort_values().index
    m, running, out = len(p), 0.0, {}
    for i, k in enumerate(order):
        running = max(running, min(1.0, (m - i) * p[k]))
        out[k] = running
    return pd.Series(out).reindex(p.index)


def response_split(dtp: pd.Series, path: pd.Series, state: pd.Series) -> dict:
    """Term premium response per 10bp of guidance surprise in each state, and the difference."""
    d = pd.DataFrame({"y": dtp, "x": path / 10, "s": state}).dropna()
    d["s"] = d.s.astype(bool)
    res = {}
    for lab, g in (("on", d[d.s]), ("off", d[~d.s])):
        if len(g) >= 8:
            b, se = _ols_hc1(g.y.to_numpy(), np.column_stack([np.ones(len(g)), g.x]))
            res[lab] = dict(coef=b[1], se=se[1], n=len(g))
        else:
            res[lab] = dict(coef=np.nan, se=np.nan, n=len(g))
    if min(res["on"]["n"], res["off"]["n"]) >= 8:
        s = d.s.astype(float).to_numpy()
        X = np.column_stack([np.ones(len(d)), d.x, s, d.x * s])
        b, se = _ols_hc1(d.y.to_numpy(), X)
        res["diff"], res["diff_se"], res["diff_p"] = b[3], se[3], _p(b[3] / se[3])
    else:
        res["diff"], res["diff_se"], res["diff_p"] = np.nan, np.nan, np.nan
    return res


def trade_split(pnl: pd.Series, state: pd.Series) -> dict:
    d = pd.DataFrame({"r": pnl, "s": state}).dropna()
    d["s"] = d.s.astype(bool)
    res = {}
    for lab, g in (("on", d[d.s].r), ("off", d[~d.s].r)):
        res[lab] = dict(mean=g.mean(), se=g.std(ddof=1) / np.sqrt(len(g)) if len(g) > 1 else np.nan, n=len(g),
                        hit=(g > 0).mean() if len(g) else np.nan)
    a, b = res["on"], res["off"]
    if min(a["n"], b["n"]) >= 8:
        diff = a["mean"] - b["mean"]
        se = np.sqrt(a["se"] ** 2 + b["se"] ** 2)
        res["diff"], res["diff_se"], res["diff_p"] = diff, se, _p(diff / se)
    else:
        res["diff"], res["diff_se"], res["diff_p"] = np.nan, np.nan, np.nan
    return res


def vol_terciles(daily: pd.DataFrame, per: pd.DataFrame) -> list[dict]:
    """The response and the trade by thirds of bond volatility, each meeting ranked against all earlier days
    (a dose-response check on the volatility split)."""
    vol = (daily.y120.diff() * 100).rolling(60).std()
    pct = vol.dropna().expanding().rank(pct=True).shift(1).reindex(daily.index)
    pos = daily.index.searchsorted(per.index)
    vp = pd.Series(pct.to_numpy()[pos - 1], index=per.index)
    out = []
    for lab, lo, hi in (("Calmest third", 0, 1 / 3), ("Middle third", 1 / 3, 2 / 3), ("Most volatile third", 2 / 3, 1)):
        g = per[(vp > lo) & (vp <= hi)]
        r = response_split(g.dtp, g.path, pd.Series(True, index=g.index))["on"]
        pn = g.pnl.dropna()
        out.append({"label": lab, "n": int(len(g)), "tp": r["coef"], "tp_se": r["se"],
                    "pnl": float(pn.mean()), "pnl_se": float(pn.std(ddof=1) / np.sqrt(len(pn))), "tn": int(len(pn))})
    return out


def current_state(daily, tbill, breakeven, fed_share, last_path_rt: pd.Series) -> dict:
    """The state of each condition today (for 'where are we now'). Uses the same rules as `states`."""
    pos = len(daily)              # as if a meeting happened the day after the last close
    fake = pd.DataFrame({"pos": [pos], "path": [np.nan], "path_rt": [np.nan]},
                        index=[daily.index[-1] + pd.Timedelta(days=1)])
    ext = pd.concat([daily, daily.iloc[[-1]].set_axis([fake.index[0]])])
    st = states(ext, fake, tbill, breakeven, fed_share).iloc[0].to_dict()
    st["big"] = np.nan            # depends on the next surprise
    return st


def run(daily: pd.DataFrame, shocks: pd.DataFrame, rt: pd.DataFrame, trades: pd.DataFrame,
        tbill: pd.Series, breakeven: pd.Series | None, fed_share: pd.Series | None):
    """Returns (table, per-meeting states, current state)."""
    day = shocks.index.normalize()
    pos = daily.index.searchsorted(day)
    ok = (pos >= 1) & (pos + H < len(daily))
    ev = pd.DataFrame({"pos": pos[ok], "path": shocks.path.to_numpy()[ok] * 100}, index=day[ok])
    r = rt.copy()
    r.index = r.index.normalize()
    ev = ev.join(r[~r.index.duplicated(keep="last")][["path_rt"]])
    ev = ev[~ev.index.duplicated(keep="last")]
    ev = ev.loc[START:]
    p = ev.pos.to_numpy()
    dtp = pd.Series((daily.tp120.to_numpy()[p + H] - daily.tp120.to_numpy()[p - 1]) * 100, index=ev.index)

    st = states(daily, ev, tbill, breakeven, fed_share)
    main = trades[trades.key == "rt_sign"].copy()
    main.index = pd.to_datetime(main.index).normalize()
    pnl = main.zero10.loc[START:]
    pnl = pnl[~pnl.index.duplicated(keep="last")]

    rows = []
    overall = response_split(dtp, ev.path, pd.Series(True, index=ev.index))
    for c in CONDITIONS:
        rs = response_split(dtp, ev.path, st[c.key])
        ts = trade_split(pnl, st[c.key].reindex(pnl.index))
        rows.append({
            "key": c.key, "name": c.name, "on": c.on, "off": c.off, "why": c.why,
            "tp_on": rs["on"]["coef"], "tp_on_se": rs["on"]["se"], "n_on": rs["on"]["n"],
            "tp_off": rs["off"]["coef"], "tp_off_se": rs["off"]["se"], "n_off": rs["off"]["n"],
            "tp_diff": rs["diff"], "tp_diff_se": rs["diff_se"], "tp_p": rs["diff_p"],
            "pnl_on": ts["on"]["mean"], "pnl_on_se": ts["on"]["se"], "tn_on": ts["on"]["n"],
            "hit_on": ts["on"]["hit"],
            "pnl_off": ts["off"]["mean"], "pnl_off_se": ts["off"]["se"], "tn_off": ts["off"]["n"],
            "hit_off": ts["off"]["hit"],
            "pnl_diff": ts["diff"], "pnl_diff_se": ts["diff_se"], "pnl_p": ts["diff_p"],
        })
    tab = pd.DataFrame(rows).set_index("key")
    tab["tp_holm"] = holm(tab.tp_p)
    tab["pnl_holm"] = holm(tab.pnl_p)
    tab.attrs["overall_tp"] = overall["on"]["coef"]
    tab.attrs["overall_pnl"] = float(pnl.mean())

    per = st.join(pd.DataFrame({"dtp": dtp, "path": ev.path, "pnl": pnl}))
    now = current_state(daily, tbill, breakeven, fed_share, ev.path_rt)
    tab.attrs["vol_terciles"] = vol_terciles(daily, per)
    return tab, per, now
