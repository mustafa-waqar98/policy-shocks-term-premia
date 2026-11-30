"""Signals a trader could actually have computed on the day: no look-ahead.

The research's target/path factors are estimated once on every meeting from 1990 to today (the
standardisation, the principal components and the scaling all use the full sample). That is fine
for describing history but not for a backtest: a 2010 trade would be using information from the
2020s. Here every number at meeting i uses only meetings 1..i (meeting i's own 30-minute surprise
is known by about 2:30pm on the day, so it is fair game):

  path_rt     the same Gurkaynak-Sack-Swanson target/path rotation, re-estimated at every meeting on
              that meeting and the ones before it (needs MIN_HISTORY meetings first)
  path_raw    model-free: the 30-minute surprise in the ~1-year-ahead contract (ED4, SOFR later)
              minus beta x the surprise in today's rate (MP1), with beta from past meetings only
  tfut10      the 10-year Treasury futures move in the same 30-minute window (yield, % points)
  react_resid the 10-year futures move minus its usual reaction to a surprise of this size, the usual
              reaction (slope) estimated on past meetings only, bp
  underreact  True when the 10-year moved less than usual in the direction of the guidance surprise
  stocks      the S&P 500 move in the window (%)

`test_realtime.py` checks the defining property: adding later meetings never changes an earlier value.
"""

import numpy as np
import pandas as pd

from tpshock import config
from tpshock.shocks.identify import target_path

MIN_HISTORY = 40


def _expanding_beta(y: np.ndarray, x: np.ndarray, i: int, min_n: int = 20) -> float:
    """OLS slope of y on x using observations before i only."""
    m = np.isfinite(y[:i]) & np.isfinite(x[:i])
    if m.sum() < min_n:
        return np.nan
    xx, yy = x[:i][m], y[:i][m]
    v = np.var(xx)
    return float(np.cov(xx, yy, bias=True)[0, 1] / v) if v > 0 else np.nan


def realtime_signals(surprises: pd.DataFrame, start_year: int = config.JK_START_YEAR,
                     min_history: int = MIN_HISTORY) -> pd.DataFrame:
    s = surprises[surprises.index.year >= start_year]
    n = len(s)
    path_rt = np.full(n, np.nan)
    target_rt = np.full(n, np.nan)
    for i in range(min_history - 1, n):
        tp = target_path(s.iloc[:i + 1])
        target_rt[i], path_rt[i] = tp.target.iloc[-1], tp.path.iloc[-1]

    mp1 = s["MP1"].to_numpy(float)
    ed4 = s["ED4"].to_numpy(float)
    tfut = s["TFUT10"].to_numpy(float) if "TFUT10" in s else np.full(n, np.nan)
    path_raw = np.full(n, np.nan)
    resid = np.full(n, np.nan)
    for i in range(n):
        b = _expanding_beta(ed4, np.nan_to_num(mp1), i)
        if np.isfinite(b) and np.isfinite(ed4[i]):
            path_raw[i] = ed4[i] - b * np.nan_to_num(mp1[i])
        g = _expanding_beta(tfut, path_rt, i)
        if np.isfinite(g) and np.isfinite(path_rt[i]) and np.isfinite(tfut[i]):
            resid[i] = tfut[i] - g * path_rt[i]
    return pd.DataFrame({
        "path_rt": path_rt * 100, "target_rt": target_rt * 100,      # bp
        "path_raw": path_raw * 100, "tfut10": tfut * 100,              # bp
        "react_resid": resid * 100, "underreact": resid * np.sign(path_rt) < 0,
        "stocks": s[config.JK_STOCK_VAR].to_numpy(float),
    }, index=s.index)
