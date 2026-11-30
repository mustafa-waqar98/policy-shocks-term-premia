"""The live record: meetings after the research, judged by the rules registered in data/reference/live_plan.json.

For every FOMC decision from LIVE_FROM on this works out:
  * what happened on the day, from daily data (available the next morning);
  * the signal, once the official 30-minute surprise is published (about two months later), or a
    hand-entered provisional one (shown, never counted);
  * the trade's P&L, marked to the latest close while it is open.

It also builds what the page needs to judge the record honestly: the range of outcomes to expect from one
meeting, and two cones for the cumulative P&L, one if the backtest's edge is real and one if it is zero.
"""

from __future__ import annotations

import json
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

from tpshock.strategy.returns import DURATION, instrument_returns
from tpshock.strategy.suite import COST, HOLD, LIVE_FROM

Z90 = NormalDist().inv_cdf(0.95)           # 90% two-sided band


def upcoming(cal: pd.DataFrame, today: pd.Timestamp) -> dict | None:
    """The next policy decision on or after today (decision days only)."""
    c = cal[cal.decision.astype(str).str.lower() == "true"]
    nxt = c[c.index >= today.normalize()]
    if nxt.empty:
        return None
    d = nxt.index[0]
    return {"date": d, "days": int((d - today.normalize()).days),
            "after": [x for x in nxt.index[1:4]]}


def day_moves(daily: pd.DataFrame, fred2y: pd.Series | None, date: pd.Timestamp) -> dict | None:
    """Close-to-close moves on the decision day (bp), and since the close before it."""
    idx = daily.index
    pos = idx.searchsorted(date)
    if pos >= len(idx) or pos < 1 or idx[pos] != date:
        return None
    before = daily.iloc[pos - 1]
    out = {k: float((daily[c].iloc[pos] - before[c]) * 100) for k, c in
           (("y10", "y120"), ("rn10", "rn120"), ("tp10", "tp120"))}
    since = daily.iloc[-1]
    out.update({f"{k}_since": float((since[c] - before[c]) * 100) for k, c in
                (("y10", "y120"), ("tp10", "tp120"))})
    if fred2y is not None:
        y2 = fred2y.reindex(idx).ffill()
        out["y2"] = float((y2.iloc[pos] - y2.iloc[pos - 1]) * 100)
    out["days_since"] = int(len(idx) - 1 - pos)
    return out


def live_trades(panel: pd.DataFrame, daily: pd.DataFrame, cal: pd.DataFrame, rt: pd.DataFrame,
                provisional: pd.DataFrame, vol_state: dict, fred2y: pd.Series | None = None) -> pd.DataFrame:
    """One row per decision from LIVE_FROM up to the latest close."""
    last = panel.index[-1]
    decisions = [d for d in cal.index if str(cal.loc[d, "decision"]).lower() == "true"
                 and pd.Timestamp(LIVE_FROM) <= d <= last]
    r = rt.copy()
    r.index = pd.to_datetime(r.index).normalize()
    rows, busy_until = [], -1
    for d in decisions:
        pos = panel.index.searchsorted(d)
        official = r.path_rt.get(d, np.nan) if "path_rt" in r else np.nan
        prov = provisional.path_bp.get(d, np.nan) if len(provisional) else np.nan
        src = "official" if np.isfinite(official) else ("provisional" if np.isfinite(prov) else None)
        path = official if src == "official" else prov
        row = {"date": d, "source": src, "path_bp": path, "volatile": vol_state.get(d),
               **(day_moves(daily, fred2y, d) or {})}
        if src is None or path == 0:
            row["status"] = "awaiting surprise data" if src is None else "no position (zero surprise)"
            rows.append(row)
            continue
        if src == "official" and pos <= busy_until:
            row["status"] = "skipped: previous trade still open"
            rows.append(row)
            continue
        sig = -np.sign(path)
        h = min(HOLD, len(panel) - 1 - pos)
        if h <= 0:
            row.update({"signal": sig, "status": "entered at the close", "days_held": 0})
            rows.append(row)
            continue
        ret = instrument_returns(panel, np.array([pos]), h)
        for inst in ("zero10", "ust10"):
            if inst in ret:
                row[inst] = float(sig * ret[inst][0] - 2 * COST * DURATION[inst])
        row.update({"signal": sig, "days_held": h, "status": "closed" if h >= HOLD else "open"})
        if src == "official":
            busy_until = pos + HOLD
        rows.append(row)
    return pd.DataFrame(rows).set_index("date") if rows else pd.DataFrame()


def cone(mu: float, sd: float, n_max: int) -> pd.DataFrame:
    """Cumulative P&L bands (90%) after n trades if each trade averages mu (edge real) or 0 (no edge)."""
    n = np.arange(0, n_max + 1)
    s = sd * np.sqrt(n)
    return pd.DataFrame({"n": n, "real_mid": mu * n, "real_lo": mu * n - Z90 * s, "real_hi": mu * n + Z90 * s,
                         "zero_lo": -Z90 * s, "zero_hi": Z90 * s})


def trades_for_t(mu: float, sd: float, t: float = 2.0) -> int:
    return int(np.ceil((t * sd / mu) ** 2)) if mu > 0 else 0


def outcome_ranges(per: pd.DataFrame, sizes: pd.Series, volatile_now: bool | None) -> dict:
    """What one meeting tends to do: 20-day term premium change for a typical hawkish surprise, with a 90%
    range from the scatter of past meetings around the fitted line. Uses meetings in the current
    volatility state when known, and all meetings otherwise."""
    d = per.dropna(subset=["dtp", "path"]).copy()
    vol = d.vol_high.map(lambda v: v is True or v == 1 or str(v) == "True")
    sets = {"all": d}
    if volatile_now is not None:
        sets["now"] = d[vol == bool(volatile_now)]
    out = {"sizes": {"median": float(sizes.median()), "p75": float(sizes.quantile(0.75)),
                     "p90": float(sizes.quantile(0.9))}}
    for name, g in sets.items():
        x, y = g.path.to_numpy(), g.dtp.to_numpy()
        b = np.polyfit(x, y, 1)
        resid = y - np.polyval(b, x)
        sd = float(np.std(resid, ddof=2))
        rows = {}
        for lab, s in (("typical", out["sizes"]["median"]), ("big", out["sizes"]["p75"]),
                       ("very big", out["sizes"]["p90"])):
            mid = float(b[0] * s)                           # response to the surprise, no intercept (drift)
            rows[lab] = {"size": s, "mid": mid, "lo": mid - Z90 * sd, "hi": mid + Z90 * sd}
        out[name] = {"n": int(len(g)), "slope_per_10bp": float(b[0] * 10), "sd": sd, "rows": rows,
                     "share_right": float(((np.sign(x) == np.sign(y)) & (x != 0)).mean())}
    return out


def load_calendar(ref: Path) -> pd.DataFrame:
    up = pd.read_csv(ref / "fomc_upcoming.csv", parse_dates=["date"]).set_index("date")
    return up.sort_index()


def load_provisional(ref: Path) -> pd.DataFrame:
    f = ref / "live_surprises.csv"
    if not f.exists():
        return pd.DataFrame(columns=["path_bp"])
    p = pd.read_csv(f, parse_dates=["date"])
    return p.set_index("date") if len(p) else pd.DataFrame(columns=["path_bp"])


def plan(ref: Path) -> dict:
    return json.loads((ref / "live_plan.json").read_text())
