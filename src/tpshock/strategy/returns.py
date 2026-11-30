"""Holding-period excess returns for the instruments the strategies trade.

Every return is measured from one close to a later close, minus what a T-bill would have paid
over the same days, so it already includes the carry and roll-down the curve had priced in.
A strategy only makes money if yields move by more than the forwards implied.

Units: basis points of price per 1 unit of the position (1 unit = one 10-year zero, one
10-year Treasury note, or one 10-year-duration unit of a curve trade).

Instruments
  zero10   10-year zero-coupon bond off the fitted Fed curve (acm_daily y120, y84 for roll-down)
  zero5    5-year zero (y60, y36)
  ust10    10-year Treasury at par (FRED DGS10): price change from the modified duration of a
           par bond, plus carry over the bill. Closest to what a desk or a futures position holds.
  curve    the 10-year against the 5-year: long one 10y zero, short two 5y zeros (same rate risk,
           so a parallel move nets out). A short position in it (-1) is a 5s10s steepener, which
           pays when the long end sells off relative to the 5-year.
"""

import numpy as np
import pandas as pd

YEAR = 252


def zero_excess(y_long: pd.Series, y_short: pd.Series, T: float, lo: float, bill: pd.Series,
                start: np.ndarray, h: int) -> np.ndarray:
    """Log excess return on a T-year zero held from the close at index `start` for h trading days.
    Yields in % (continuously compounded); y_short is the lo-year yield, used to interpolate the
    (T - h/252)-year yield at exit."""
    yl, ys, b = y_long.to_numpy() / 100, y_short.to_numpy() / 100, bill.to_numpy() / 100
    tau = h / YEAR
    end = start + h
    y_exit = yl[end] - tau * (yl[end] - ys[end]) / (T - lo)
    return 1e4 * (T * yl[start] - (T - tau) * y_exit - b[start] * tau)


def par_duration(y: np.ndarray, years: float = 10) -> np.ndarray:
    """Modified duration of a semi-annual par bond at yield y (decimal)."""
    y = np.maximum(y, 1e-6)
    return (1 - (1 + y / 2) ** (-2 * years)) / y


def par_excess(y_par: pd.Series, bill: pd.Series, start: np.ndarray, h: int) -> np.ndarray:
    """Approximate excess return on a 10y par Treasury: -duration x yield change + carry."""
    y, b = y_par.to_numpy() / 100, bill.to_numpy() / 100
    end = start + h
    dur = par_duration(y[start])
    dy = y[end] - y[start]
    return 1e4 * (-dur * dy + 0.5 * dur ** 2 * dy ** 2 + (y[start] - b[start]) * h / YEAR)


def instrument_returns(panel: pd.DataFrame, start: np.ndarray, h: int) -> dict[str, np.ndarray]:
    """Excess returns for every instrument the panel supports. panel: daily, aligned, with columns
    y120, y84, y60, y36 (model curve, %), DGS10 (%), bill (% cc)."""
    out = {}
    if {"y120", "y84"} <= set(panel):
        out["zero10"] = zero_excess(panel.y120, panel.y84, 10, 7, panel.bill, start, h)
    if {"y60", "y36"} <= set(panel):
        out["zero5"] = zero_excess(panel.y60, panel.y36, 5, 3, panel.bill, start, h)
    if "zero10" in out and "zero5" in out:
        out["curve"] = out["zero10"] - 2 * out["zero5"]
    if "DGS10" in panel:
        out["ust10"] = par_excess(panel.DGS10, panel.bill, start, h)
    return out


# rate risk per unit, in years of duration, used to charge transaction costs in yield terms
DURATION = {"zero10": 10.0, "zero5": 5.0, "ust10": 8.5, "curve": 20.0}
