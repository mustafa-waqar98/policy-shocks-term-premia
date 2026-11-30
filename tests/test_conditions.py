import numpy as np
import pandas as pd

from tpshock.transmission.conditions import holm, response_split, states


def _fake(n=900, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2004-01-01", periods=n)
    daily = pd.DataFrame({"y120": 4 + np.cumsum(rng.normal(0, 0.05, n)),
                          "tp120": 1 + np.cumsum(rng.normal(0, 0.03, n))}, index=idx)
    tbill = pd.Series(np.r_[np.full(n // 2, 0.1), np.linspace(0.1, 3, n - n // 2)], index=idx)
    be = pd.Series(2 + np.cumsum(rng.normal(0, 0.02, n)), index=idx)
    fs = pd.Series(np.linspace(0.1, 0.3, 60), index=pd.date_range("2003-01-31", periods=60, freq="ME"))
    pos = np.arange(100, n - 30, 40)
    ev = pd.DataFrame({"pos": pos, "path": rng.normal(0, 5, len(pos)), "path_rt": rng.normal(0, 5, len(pos))},
                      index=idx[pos])
    return daily, tbill, be, fs, ev


def test_states_use_no_future_data():
    daily, tbill, be, fs, ev = _fake()
    base = states(daily, ev, tbill, be, fs)
    cut = ev.index[len(ev) // 2]
    d2, t2, b2 = daily.copy(), tbill.copy(), be.copy()
    later = d2.index >= cut
    d2.loc[later, ["y120", "tp120"]] *= 5          # wreck everything from the meeting day on
    t2[t2.index >= cut] += 7
    b2[b2.index >= cut] -= 3
    ev2 = ev.copy()
    ev2.loc[ev2.index > cut, "path_rt"] *= 100
    new = states(d2, ev2, t2, b2, fs)
    early = base.index <= cut
    pd.testing.assert_frame_equal(base[early], new[early])


def test_response_split_recovers_different_slopes():
    rng = np.random.default_rng(1)
    n = 400
    path = pd.Series(rng.normal(0, 10, n))
    s = pd.Series(rng.random(n) > 0.5)
    y = np.where(s, 2.5, 0.0) * path + rng.normal(0, 5, n)
    r = response_split(pd.Series(y), path, s)
    assert abs(r["on"]["coef"] - 25) < 4 and abs(r["off"]["coef"]) < 4 and r["diff_p"] < 0.001


def test_holm_is_monotone_and_capped():
    p = pd.Series({"a": 0.01, "b": 0.04, "c": 0.5})
    h = holm(p)
    assert h["a"] == 0.03 and h["b"] == 0.08 and h["c"] == 0.5
