"""The defining property of the real-time signals: adding later meetings never changes an earlier value."""

import numpy as np
import pandas as pd

from tpshock.strategy.realtime import realtime_signals
from tpshock.strategy.suite import deflated_sharpe, holm, permutation_p


def _fake_surprises(n=120, seed=3):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("1990-01-31", periods=n, freq="45D")
    target = rng.normal(0, 0.05, n)
    path = rng.normal(0, 0.05, n)
    df = pd.DataFrame({"MP1": target, "FF4": target + 0.3 * path, "ED2": 0.6 * target + 0.7 * path,
                       "ED3": 0.4 * target + 0.9 * path, "ED4": 0.3 * target + path,
                       "TFUT10": 0.4 * path + rng.normal(0, 0.01, n), "SP500": -2 * path + rng.normal(0, 0.3, n)},
                      index=idx)
    return df


def test_no_look_ahead():
    s = _fake_surprises()
    full = realtime_signals(s, min_history=30)
    for cut in (50, 80, 110):
        part = realtime_signals(s.iloc[:cut], min_history=30)
        cols = ["path_rt", "target_rt", "path_raw", "react_resid"]
        assert np.allclose(part[cols].to_numpy(), full[cols].iloc[:cut].to_numpy(), equal_nan=True)


def test_realtime_path_tracks_the_true_path():
    s = _fake_surprises(n=200)
    rt = realtime_signals(s, min_history=30).iloc[60:]
    true = 0.0 * s.MP1 + s.ED4 - 0.3 * s.MP1
    assert np.corrcoef(rt.path_rt, true.iloc[60:])[0, 1] > 0.95


def test_permutation_p_is_small_for_skill_and_calibrated_for_luck():
    rng = np.random.default_rng(0)
    r = rng.normal(0, 100, 300)
    idx = pd.date_range("2008-01-01", periods=300, freq="45D")
    skill = pd.DataFrame({"signal": np.sign(r + rng.normal(0, 150, 300)), "ret_zero10": r}, index=idx)
    skill["zero10"] = skill.signal * r
    assert permutation_p(skill, n_perm=2000)[0] < 0.01
    # random strategies: about 5% should look significant at the 5% level, and the average p about 0.5
    ps = []
    for seed in range(120):
        s = np.random.default_rng(seed + 100).choice([-1.0, 1.0], 300)
        ps.append(permutation_p(pd.DataFrame({"signal": s, "ret_zero10": r, "zero10": s * r}, index=idx),
                                n_perm=300, seed=seed)[0])
    ps = np.array(ps)
    assert (ps < 0.05).mean() < 0.12 and 0.4 < ps.mean() < 0.6


def test_holm_and_deflated_sharpe():
    adj = holm({"a": 0.01, "b": 0.02, "c": 0.5})
    assert np.isclose(adj["a"], 0.03) and np.isclose(adj["b"], 0.04) and np.isclose(adj["c"], 0.5)
    trials = np.array([0.0, 0.05, 0.1, 0.15, 0.2])
    assert deflated_sharpe(0.4, 150, 0, 3, trials) > deflated_sharpe(0.2, 150, 0, 3, trials)
