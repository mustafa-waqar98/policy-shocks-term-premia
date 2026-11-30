import numpy as np
import pandas as pd

from tpshock.strategy.live import cone, live_trades, trades_for_t, upcoming
from tpshock.strategy.suite import stats


def test_cone_and_trades_needed():
    c = cone(45.0, 275.0, 10)
    assert c.real_mid.iloc[-1] == 450.0 and c.zero_hi.iloc[0] == 0
    assert np.isclose(c.real_hi.iloc[4] - c.real_mid.iloc[4], c.zero_hi.iloc[4])
    assert trades_for_t(45.0, 275.0) == int(np.ceil((2 * 275 / 45) ** 2))


def test_upcoming_skips_meetings_without_a_decision():
    cal = pd.DataFrame({"decision": [True, False, True]},
                       index=pd.to_datetime(["2027-09-15", "2027-10-27", "2027-11-17"]))
    nxt = upcoming(cal, pd.Timestamp("2027-09-20"))
    assert nxt["date"] == pd.Timestamp("2027-11-17")


def _panel(n=120):
    idx = pd.bdate_range("2026-12-01", periods=n)
    y = np.linspace(4.0, 4.6, n)
    return pd.DataFrame({"y120": y, "y84": y - 0.1, "y60": y - 0.2, "y36": y - 0.3, "y24": y - 0.4,
                         "bill": 4.0, "DGS10": y}, index=idx)


def test_live_trades_status_and_sign():
    panel = _panel()
    daily = panel.assign(rn120=panel.y120 - 0.5, tp120=0.5)
    days = panel.index
    cal = pd.DataFrame({"decision": [True, True, True]}, index=[days[5], days[30], days[110]])
    rt = pd.DataFrame({"path_rt": [5.0]}, index=[days[5]])                   # official, hawkish
    prov = pd.DataFrame({"path_bp": [-3.0]}, index=[days[30]])               # provisional, dovish
    t = live_trades(panel, daily, cal, rt, prov, {})
    assert t.loc[days[5], "status"] == "closed" and t.loc[days[5], "signal"] == -1
    assert t.loc[days[5], "zero10"] > 0                                       # yields rose: short wins
    assert t.loc[days[30], "source"] == "provisional" and t.loc[days[30], "signal"] == 1
    assert t.loc[days[110], "status"] == "awaiting surprise data"


def test_stats_year_clustering_and_best_years():
    idx = pd.to_datetime([f"{y}-0{m}-15" for y in range(2010, 2020) for m in (3, 6, 9)])
    pnl = pd.Series(1.0, index=idx)
    pnl.loc["2015"] = 50.0
    s = stats(pnl)
    assert s["years"] == 10 and "2015" in s["best3_years"]
    assert np.isclose(s["rest_bp"], 21.0)            # 7 ordinary years x 3 trades x 1bp
