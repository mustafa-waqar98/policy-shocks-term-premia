import numpy as np
import pandas as pd

from tpshock.strategy import backtest as bt
from tpshock.strategy.returns import YEAR, zero_excess
from tpshock.strategy.rules import guidance_sign, guidance_sized


def test_flat_curve_earns_only_carry():
    idx = pd.bdate_range("2020-01-01", periods=60)
    flat = pd.Series(4.0, index=idx)
    bill = pd.Series(1.0, index=idx)
    r = zero_excess(flat, flat, 10, 7, bill, np.array([0]), 20)
    assert np.isclose(r[0], 1e4 * (0.04 - 0.01) * 20 / YEAR)


def _panel_with_drift(n=900, every=40, drift_bp=20.0, seed=1):
    """Yields that rise drift_bp over the 20 days after each hawkish guidance surprise."""
    idx = pd.bdate_range("2010-01-01", periods=n)
    rng = np.random.default_rng(seed)
    meet = np.arange(30, n - 30, every)
    path = rng.choice([-1.0, 1.0], size=len(meet)) * rng.uniform(1, 8, size=len(meet))
    level = np.zeros(n)
    for p, s in zip(meet, path, strict=True):
        level[p + 1:p + 21] += np.sign(s) * drift_bp / 100 / 20
    level = np.cumsum(level) + rng.normal(0, 0.002, n).cumsum()
    panel = pd.DataFrame({"y120": 4 + level, "y84": 3.8 + level, "y60": 3.5 + level, "y36": 3.2 + level,
                          "y24": 3.0 + level, "bill": 3.0, "DGS10": 4 + level}, index=idx)
    shocks = pd.DataFrame({"path": path / 100, "target": 0.0}, index=idx[meet])
    return panel, shocks


def test_guidance_rule_finds_a_planted_drift_and_benchmark_does_not():
    panel, shocks = _panel_with_drift()
    ev = bt.events(shocks, panel)
    win = bt.stats(bt.run(guidance_sign, ev, panel, h=20, cost_bp=0.0).zero10)
    always = bt.stats(bt.run(lambda e: pd.Series(-1.0, index=e.index), ev, panel, h=20, cost_bp=0.0).zero10)
    assert win["mean_bp"] > 150 and win["hit"] > 0.9
    assert abs(always["mean_bp"]) < win["mean_bp"] / 2


def test_one_position_at_a_time_and_costs():
    panel, shocks = _panel_with_drift(every=10)
    ev = bt.events(shocks, panel)
    a = bt.run(guidance_sign, ev, panel, h=20, cost_bp=0.0)
    b = bt.run(guidance_sign, ev, panel, h=20, cost_bp=0.0, one_at_a_time=False)
    assert len(a) < len(b)
    assert (a.entry.iloc[1:].to_numpy() > a.exit.iloc[:-1].to_numpy()).all()
    c = bt.run(guidance_sign, ev, panel, h=20, cost_bp=0.5)
    assert np.allclose(a.zero10 - c.zero10, 2 * 0.5 * 10)


def test_sized_rule_has_no_look_ahead():
    ev = pd.DataFrame({"path": [2.0, 4.0, 100.0]}, index=pd.bdate_range("2020-01-01", periods=3))
    pos = guidance_sized(ev)
    # the second trade is scaled by the first surprise only, not by the huge third one
    assert np.isclose(pos.iloc[1], -4.0 / 2.0)
