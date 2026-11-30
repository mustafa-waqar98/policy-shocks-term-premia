"""Trading rules. Each one turns what is known at the meeting-day close into a position.

Sign convention: +1 = long bonds (betting yields fall), -1 = short bonds (yields rise).
On the curve instrument (long 10y vs 5y), -1 is a steepener: a bet that the long end sells off
relative to the 5-year.

All rules use only information available at the close of the meeting day:
  - the 30-minute surprises (target, path) are known by about 2:30pm ET
  - the 2-year yield's change on the day is known at the close
The size-weighted rule scales by the average size of past surprises only (no look-ahead).
"""

import numpy as np
import pandas as pd


def guidance_sign(ev: pd.DataFrame) -> pd.Series:
    """Short bonds after a hawkish guidance (path) surprise, long after a dovish one."""
    return -np.sign(ev.path)


def guidance_sized(ev: pd.DataFrame, cap: float = 3.0) -> pd.Series:
    """Position proportional to the guidance surprise, in units of the average past surprise."""
    scale = ev.path.abs().expanding().mean().shift(1).bfill()
    return (-ev.path / scale).clip(-cap, cap)


def guidance_big(ev: pd.DataFrame, k: float = 3.0) -> pd.Series:
    """Trade only guidance surprises of at least k bp."""
    return (-np.sign(ev.path)).where(ev.path.abs() >= k, 0.0)


def fred_2y(ev: pd.DataFrame, k: float = 0.0) -> pd.Series:
    """FRED-only version anyone can run: follow the 2-year's move on the meeting day."""
    return (-np.sign(ev.d2y)).where(ev.d2y.abs() > k, 0.0)


def target_fade(ev: pd.DataFrame) -> pd.Series:
    """The other half of the finding: a hawkish surprise in today's rate lowered the term premium.
    Long bonds after a hawkish target surprise. Exploratory: the 20-day effect was not significant."""
    return np.sign(ev.target)


def always_short(ev: pd.DataFrame) -> pd.Series:
    """Benchmark: short bonds after every meeting, whatever happened. Shows what the period's
    trend in yields and the carry cost would have done on their own."""
    return pd.Series(-1.0, index=ev.index)


RULES = {
    "Guidance surprise, sign": guidance_sign,
    "Guidance surprise, sized": guidance_sized,
    "Guidance surprise, 3bp+ only": guidance_big,
    "FRED only: follow the 2y on the day": fred_2y,
    "FRED only, 2y moved 3bp+": lambda ev: fred_2y(ev, k=3.0),
    "Target fade (exploratory)": target_fade,
    "Benchmark: always short": always_short,
}
