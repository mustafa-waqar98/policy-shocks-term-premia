"""End-to-end steps. Each one reads from data/ and writes to data/processed/."""

import json
import logging
import os

import numpy as np
import pandas as pd

from tpshock import config
from tpshock.data import acm_official, fomc, fred, gsw
from tpshock.models.acm import ACM
from tpshock.shocks.identify import build_shocks
from tpshock.transmission import scorecard
from tpshock.transmission.forwards import forward_panel
from tpshock.transmission.lp import fomc_day_table, local_projections, ols
from tpshock.transmission.robustness import robustness_table
from tpshock.transmission.single_meeting import run as single_meeting_tests

log = logging.getLogger("tpshock")
P = config.PROCESSED


def fetch():
    """Download the latest raw data. If a source fails (a site down for the night, or one that
    turns away cloud servers), keep the copy saved by the last good run and carry on, so one bad
    night doesn't stop the whole rebuild. Each such fallback is flagged on the GitHub run page."""
    config.RAW.mkdir(parents=True, exist_ok=True)
    raw, fred_dir = config.RAW, config.RAW / "fred"
    jobs = [("GSW yield curve", lambda: gsw.download(raw / "feds200628.csv"), raw / "feds200628.csv"),
            ("JK surprises", lambda: fomc.download_surprises(raw / "fomc_surprises_jk.csv"),
             raw / "fomc_surprises_jk.csv"),
            ("JK published shocks", lambda: fomc.download_published(raw / "shocks_fed_jk_t.csv"),
             raw / "shocks_fed_jk_t.csv"),
            ("NY Fed ACM (validation)", lambda: acm_official.download(raw / "ACMTermPremium.xls"),
             raw / "ACMTermPremium.xls")]
    jobs += [(f"FRED {s}", lambda s=s: fred.download(s, fred_dir), fred_dir / f"{s}.csv")
             for s in config.FRED_SERIES]
    stale, missing = [], []
    for name, fn, dest in jobs:
        try:
            fn()
            log.info("fetched %s", name)
        except Exception as exc:  # keep going; the last good copy may exist
            if dest.exists():
                saved = pd.Timestamp(dest.stat().st_mtime, unit="s").strftime("%Y-%m-%d")
                log.warning("could not fetch %s (%s); using the copy saved %s", name, exc, saved)
                stale.append(f"{name} (saved {saved})")
            else:
                log.warning("could not fetch %s and no saved copy exists: %s", name, exc)
                missing.append(name)
    if stale:
        _annotate("warning", "Kept the last good copy for: " + ", ".join(stale))
    if missing:
        _annotate("error", "No data at all for: " + ", ".join(missing))
    return stale, missing


def _annotate(level: str, msg: str) -> None:
    """Show a message on the GitHub Actions run page (no-op when run locally)."""
    if os.environ.get("GITHUB_ACTIONS") == "true":
        print(f"::{level} title=Data download::{msg}", flush=True)


def fit_term_premium():
    params = gsw.load()
    mats = list(range(1, config.ACM_MAX_MATURITY + 1))
    monthly = gsw.svensson(gsw.month_end(params).loc[config.ACM_START:], mats)
    short = None
    if config.SHORT_RATE == "tbill":
        # T-bill rate on (or just before) each month-end date of the curve
        bill = fred.tbill_cc().sort_index()
        short = bill.reindex(monthly.index, method="ffill")
        log.info("short rate: 3-month T-bill (mean %.2f%%)", short.mean())
    else:
        log.info("short rate: 1-month yield from the fitted curve")

    def fit(bias_correct):
        m = ACM(config.ACM_N_FACTORS, config.ACM_RETURN_MATURITIES, config.ACM_MAX_MATURITY,
                bias_correct=bias_correct)
        return m.fit(monthly, short_rate=short) if short is not None else m.fit(monthly)

    model = fit(bias_correct=False)
    model_bc = fit(bias_correct=True)   # robustness: small-sample bias-corrected dynamics

    daily_yields = gsw.svensson(params.loc[config.ACM_START:], mats)
    daily = model.decompose(daily_yields, config.REPORT_MATURITIES)
    bc = model_bc.decompose(daily_yields, [60, 120])[["rn60", "tp60", "rn120", "tp120"]].add_suffix("_bc")
    daily = daily.join(bc)
    monthly_out = model.decompose(monthly, config.REPORT_MATURITIES)
    monthly_bc = model_bc.decompose(monthly, [120])

    P.mkdir(parents=True, exist_ok=True)
    daily.round(4).to_csv(P / "acm_daily.csv")
    monthly_out.join(monthly_bc[["tp120"]].add_suffix("_bc")).round(4).to_csv(P / "acm_monthly.csv")
    fit_err = (monthly_out["y120"] - monthly[120]).abs().mean() * 100
    persistence = lambda m: float(np.abs(np.linalg.eigvals(m.result.phi)).max())  # noqa: E731
    meta = {"sample": [str(monthly.index[0].date()), str(monthly.index[-1].date())],
            "n_months": len(monthly), "mean_abs_fit_error_10y_bp": round(float(fit_err), 2),
            "pricing_error_sd_bp_per_month": round(float(np.sqrt(model.result.sigma2_e) * 1e4), 1),
            "var_persistence_ols": round(persistence(model), 4),
            "var_persistence_bias_corrected": round(persistence(model_bc), 4),
            "tp10_sd_ols": round(float(monthly_out.tp120.std()), 3),
            "tp10_sd_bias_corrected": round(float(monthly_bc.tp120.std()), 3)}
    (P / "acm_meta.json").write_text(json.dumps(meta, indent=2))
    log.info("ACM fitted on %s months, last date %s", len(monthly), daily.index[-1].date())
    return model


def validate_term_premium():
    """Compare our 10y term premium to the NY Fed's published ACM series."""
    try:
        off = acm_official.load()
    except Exception as exc:
        log.warning("official ACM file not available: %s", exc)
        return None
    ours = pd.read_csv(P / "acm_monthly.csv", index_col=0, parse_dates=True)
    ours.index = ours.index.to_period("M")
    off.index = off.index.to_period("M")
    j = ours[["tp120", "tp24"]].join(off[["ACMTP10", "ACMTP02"]], how="inner").dropna()
    stats = {"months_compared": len(j),
             "corr_10y": round(float(j.tp120.corr(j.ACMTP10)), 4),
             "corr_10y_monthly_changes": round(float(j.tp120.diff().corr(j.ACMTP10.diff())), 4),
             "rmse_10y_bp": round(float(np.sqrt(((j.tp120 - j.ACMTP10) ** 2).mean()) * 100), 1),
             "mean_gap_10y_bp": round(float((j.tp120 - j.ACMTP10).mean() * 100), 1),
             "corr_2y": round(float(j.tp24.corr(j.ACMTP02)), 4)}
    # Everything downstream uses changes, so compare daily changes too, and on FOMC days
    try:
        off_d = acm_official.load(sheet="ACM Daily")
        ours_d = pd.read_csv(P / "acm_daily.csv", index_col=0, parse_dates=True)
        jd = ours_d[["tp120"]].join(off_d[["ACMTP10"]], how="inner").dropna().diff().dropna()
        stats["corr_10y_daily_changes"] = round(float(jd.tp120.corr(jd.ACMTP10)), 4)
        if (P / "shocks.csv").exists():
            days = pd.read_csv(P / "shocks.csv", index_col=0, parse_dates=True).index.normalize()
            jf = jd[jd.index.isin(days)]
            stats["corr_10y_fomc_day_changes"] = round(float(jf.tp120.corr(jf.ACMTP10)), 4)
            stats["fomc_days_compared"] = len(jf)
    except Exception as exc:
        log.warning("daily comparison skipped: %s", exc)
    j.to_csv(P / "acm_vs_official.csv")
    (P / "acm_validation.json").write_text(json.dumps(stats, indent=2))
    log.info("validation vs NY Fed: %s", stats)
    return stats


def identify_shocks():
    s = fomc.load_surprises()
    shocks = build_shocks(s)
    shocks.to_csv(P / "shocks.csv")
    try:
        pub = fomc.load_published()
        a, b = shocks.copy(), pub.copy()
        a.index, b.index = a.index.floor("min"), b.index.floor("min")
        j = a.join(b.add_suffix("_pub"), how="inner")
        diff = max(float((j[c] - j[c + "_pub"]).abs().max())
                   for c in ["pc1", "MP_pm", "CBI_pm", "MP_median", "CBI_median"])
        (P / "shocks_validation.json").write_text(json.dumps(
            {"meetings": len(j), "max_abs_diff_vs_published": diff}, indent=2))
        log.info("shocks match JK published to within %.1e", diff)
    except Exception as exc:
        log.warning("could not compare with published shocks: %s", exc)
    return shocks


def transmission():
    daily = pd.read_csv(P / "acm_daily.csv", index_col=0, parse_dates=True)
    shocks = pd.read_csv(P / "shocks.csv", index_col=0, parse_dates=True)

    all_fred = fred.load_all()
    extra = all_fred[[c for c in config.FRED_OUTCOMES if c in all_fred]]
    if not extra.empty:
        if "DTWEXBGS" in extra:
            extra["DTWEXBGS"] = np.log(extra["DTWEXBGS"])  # the x100 in the projections then gives % changes
        daily = daily.join(extra, how="left")

    # FOMC-day split for every meeting
    table = fomc_day_table(daily, shocks)
    table.round(5).to_csv(P / "fomc_days.csv")

    # same-day regressions, full sample and by regime
    regimes = {"1990-2007": ("1990", "2007"), "2008-present": ("2008", "2100"), "all": ("1990", "2100")}
    rows = []
    for name, (a, b) in regimes.items():
        t = table.loc[a:b]
        for shock_set in (["MP_median", "CBI_median"], ["target", "path"]):
            for y in ["d_yield", "d_expectations", "d_term_premium"]:
                ok = t[y].notna()
                X = np.column_stack([np.ones(ok.sum()), t.loc[ok, shock_set].to_numpy()])
                coef, se, r2 = ols(t.loc[ok, y].to_numpy(), X, lags=1)
                for i, s in enumerate(shock_set):
                    rows.append({"regime": name, "outcome": y, "shock": s,
                                 "bp_per_10bp": coef[i + 1] * 0.10, "se": se[i + 1] * 0.10,
                                 "r2": r2, "n": int(ok.sum())})
    pd.DataFrame(rows).round(4).to_csv(P / "event_regressions.csv", index=False)

    outcomes = [c for c in ["y24", "y120", "rn120", "tp120", *config.FRED_OUTCOMES] if c in daily]
    irf = pd.concat([
        local_projections(daily[outcomes], shocks, ["MP_median", "CBI_median"], config.LP_HORIZONS),
        local_projections(daily[outcomes], shocks, ["target", "path"], config.LP_HORIZONS),
    ])
    irf.round(4).to_csv(P / "irf.csv", index=False)

    # Far-forward split: expected vs term premium, real vs inflation
    fwd = None
    try:
        fwd = forward_panel(daily, all_fred)
        fwd_irf = pd.concat([local_projections(fwd, shocks, s, config.LP_HORIZONS)
                             for s in (["MP_median", "CBI_median"], ["target", "path"])])
        fwd_irf.round(4).to_csv(P / "irf_forwards.csv", index=False)
        log.info("forward split done: %s", ", ".join(fwd.columns))
    except NotImplementedError as exc:
        log.warning("skipping forward split: %s", exc)

    panel = daily.join(fwd) if fwd is not None else daily
    robustness_table(panel, shocks).round(4).to_csv(P / "robustness.csv", index=False)

    # Full response paths by era, for the dashboard's headline charts
    era_cols = [c for c in ["y24", "y120", "rn120", "tp120", *config.FRED_OUTCOMES, "fwd_nominal", "fwd_expected",
                            "fwd_tp", "fwd_real", "fwd_breakeven"] if c in panel]
    eras = []
    for era, (a, b) in {"all": ("1990", "2100"), "1990-2007": ("1990", "2007"),
                        "2008-present": ("2008", "2100")}.items():
        for s in (["target", "path"], ["MP_median", "CBI_median"]):
            eras.append(local_projections(panel[era_cols], shocks.loc[a:b], s, list(range(61))).assign(era=era))
    pd.concat(eras).round(4).to_csv(P / "irf_eras.csv", index=False)

    # Single-meeting tests: hit rates after meetings vs meeting-free windows
    sm = single_meeting_tests(all_fred, daily, shocks)
    if not sm.empty:
        sm.round(4).to_csv(P / "single_meeting.csv", index=False)
        (P / "single_meeting_meta.json").write_text(json.dumps(
            {"zero_2y_moves_on_meeting_days": sm.attrs.get("zero_2y_moves_on_meeting_days")}, indent=2))
    # Live scorecard for the published call
    if {"DGS2", "DFII5", "DFII10"} <= set(all_fred.columns):
        card = scorecard.score(all_fred, config.SCORECARD_MEETINGS, config.SCORECARD_CALLS)
        card.to_csv(P / "scorecard.csv", index=False)
        (P / "scorecard_meta.json").write_text(json.dumps(scorecard.tally(card), indent=2))
    log.info("transmission done: %s meetings", len(table))


def strategies(n_perm: int = 10000):
    """The trading suite (tpshock.strategy.suite): real-time signals, every strategy, permutation tests.
    Writes the files the dashboard's 'Can you trade it?' section reads."""
    from tpshock.strategy import suite
    from tpshock.strategy.__main__ import load_panel
    from tpshock.strategy.realtime import realtime_signals

    panel = load_panel()
    shocks = pd.read_csv(P / "shocks.csv", index_col=0, parse_dates=True)
    rt = realtime_signals(fomc.load_surprises())
    rt.to_csv(P / "signals_realtime.csv")
    sup_file = config.ROOT / "data" / "reference" / "supply_monthly.csv"
    sup = pd.read_csv(sup_file, index_col=0, parse_dates=True) if sup_file.exists() else None
    summ, trades, blend, nulls, ev = suite.evaluate(panel, shocks, rt, sup, n_perm=n_perm)

    meta_rows = {st.key: {"name": st.name, "idea": st.idea, "family": st.family, "expect": st.expect,
                          "hold": str(st.hold)} for st in suite.STRATEGIES}
    meta_rows["blend"] = {"name": "Blend of the main ideas", "idea": "Equal-weight average of: " + ", ".join(
        meta_rows[k]["name"] for k in suite.BLEND) + ".", "family": False, "expect": "works", "hold": "mixed"}
    summ = summ.merge(pd.DataFrame(meta_rows).T.rename_axis("key").reset_index(), on="key", how="left")
    summ.round(5).to_csv(P / "strategy_suite.csv", index=False)

    tr = [t.assign(key=k)[["key", "signal", "hold", "zero10", "ust10"]] for k, t in trades.items() if not t.empty]
    tr += [pd.DataFrame({"key": "blend", "signal": np.nan, "hold": np.nan, "zero10": blend["zero10"],
                         "ust10": blend["ust10"]})]
    pd.concat(tr).rename_axis("date").round(3).to_csv(P / "strategy_suite_trades.csv")

    perm = {}
    for k, v in nulls.items():
        counts, edges = np.histogram(v["null"], bins=60)
        perm[k] = {"p": v["p"], "counts": counts.tolist(), "edges": np.round(edges, 2).tolist()}
    # the main strategy at every holding period (all with the same real-time signal)
    import dataclasses

    from tpshock.strategy.suite import forward_returns
    from tpshock.strategy.suite import run as run_strategy
    R = forward_returns(panel, ev)
    main = next(st for st in suite.STRATEGIES if st.key == "rt_sign")
    hold_curve = []
    for h in suite.HORIZONS:
        t = run_strategy(dataclasses.replace(main, hold=h), ev, R).loc["2008":]
        st_ = suite.stats(t.zero10)
        hold_curve.append({"hold": h, "mean_bp": round(st_["mean_bp"], 2), "t": round(st_["t"], 2),
                           "trades": st_["trades"], "hit": round(st_["hit"], 3)})
    post = ev.loc["2008":]
    meta = {"hold_curve": hold_curve, "hold": suite.HOLD, "cost_bp": suite.COST, "live_from": suite.LIVE_FROM,
            "n_perm": n_perm,
            "n_family": int(sum(st.family for st in suite.STRATEGIES)),
            "rt_corr": round(float(post[["path_rt", "path"]].corr().iloc[0, 1]), 4),
            "rt_sign_agree": round(float((np.sign(post.path_rt) == np.sign(post.path)).mean()), 4),
            "raw_sign_agree": round(float((np.sign(post.path_raw) == np.sign(post.path)).mean()), 4),
            "perm": perm}
    (P / "strategy_meta.json").write_text(json.dumps(meta))
    log.info("strategies done: %d strategies, %d permutations", len(trades), n_perm)


def conditions():
    """When does it work? The effect and the trade split by market conditions (tpshock.transmission.conditions)."""
    from tpshock.transmission import conditions as cond

    daily = pd.read_csv(P / "acm_daily.csv", index_col=0, parse_dates=True)
    shocks = pd.read_csv(P / "shocks.csv", index_col=0, parse_dates=True)
    rt = pd.read_csv(P / "signals_realtime.csv", index_col=0, parse_dates=True)
    trades = pd.read_csv(P / "strategy_suite_trades.csv", index_col=0, parse_dates=True)
    tbill = fred.load("DTB3")
    try:
        be = fred.load("T10YIE")
    except FileNotFoundError:
        be = None
    sup_file = config.ROOT / "data" / "reference" / "supply_monthly.csv"
    fs = (pd.read_csv(sup_file, index_col=0, parse_dates=True).fed_share_of_duration
          if sup_file.exists() else None)
    tab, per, now = cond.run(daily, shocks, rt, trades, tbill, be, fs)
    tab.round(4).to_csv(P / "conditions.csv")
    per.to_csv(P / "conditions_meetings.csv")
    meta = {"overall_tp": tab.attrs["overall_tp"], "overall_pnl": tab.attrs["overall_pnl"], "h": cond.H,
            "start": cond.START, "vol_terciles": tab.attrs["vol_terciles"],
            "asof": daily.index[-1].strftime("%Y-%m-%d"),
            "now": {k: (None if pd.isna(v) else bool(v)) for k, v in now.items()}}
    (P / "conditions_meta.json").write_text(json.dumps(meta, indent=2))
    log.info("conditions: %d splits written", len(tab))
    return tab


def live(today: pd.Timestamp | None = None):
    """The live record and the next meeting (tpshock.strategy.live). Writes live.json for the dashboard."""
    from tpshock.strategy import live as lv
    from tpshock.strategy.__main__ import load_panel
    from tpshock.transmission import conditions as cond

    ref = config.ROOT / "data" / "reference"
    today = pd.Timestamp(today or pd.Timestamp.today()).normalize()
    panel = load_panel()
    daily = pd.read_csv(P / "acm_daily.csv", index_col=0, parse_dates=True)
    rt = pd.read_csv(P / "signals_realtime.csv", index_col=0, parse_dates=True)
    cal = lv.load_calendar(ref)
    prov = lv.load_provisional(ref)
    tbill = fred.load("DTB3")
    try:
        be = fred.load("T10YIE")
    except FileNotFoundError:
        be = None
    try:
        y2 = fred.load("DGS2")
    except FileNotFoundError:
        y2 = None
    sup_file = ref / "supply_monthly.csv"
    fs = pd.read_csv(sup_file, index_col=0, parse_dates=True).fed_share_of_duration if sup_file.exists() else None

    # volatility state at each live decision, by the same rule as the 'When' page
    dates = [d for d in cal.index if d >= pd.Timestamp(suite_live_from()) and d <= daily.index[-1]]
    vol_state = {}
    if dates:
        pos = daily.index.searchsorted(dates)
        ev = pd.DataFrame({"pos": pos, "path": np.nan, "path_rt": np.nan}, index=pd.DatetimeIndex(dates))
        ev = ev[(ev.pos >= 1) & (ev.pos < len(daily))]
        st = cond.states(daily, ev, tbill, be, fs)
        vol_state = {d: (None if pd.isna(v) else bool(v)) for d, v in st.vol_high.items()}
    trades = lv.live_trades(panel, daily, cal, rt, prov, vol_state, y2)

    summ = pd.read_csv(P / "strategy_suite.csv")
    m = summ[(summ.key == "rt_sign") & (summ.instrument == "zero10") & (summ.period == "2008 on")].iloc[0]
    hist = pd.read_csv(P / "strategy_suite_trades.csv", index_col=0, parse_dates=True)
    h = hist[hist.key == "rt_sign"].zero10.loc["2008":]
    mu, sd = float(h.mean()), float(h.std())
    per = pd.read_csv(P / "conditions_meetings.csv", index_col=0, parse_dates=True)
    cmeta = json.loads((P / "conditions_meta.json").read_text())
    sizes = rt.loc["2008":].path_rt.abs().dropna()
    ranges = lv.outcome_ranges(per, sizes, cmeta["now"].get("vol_high"))
    nxt = lv.upcoming(cal, today)
    out = {
        "today": today.strftime("%Y-%m-%d"),
        "next": None if nxt is None else {"date": nxt["date"].strftime("%Y-%m-%d"), "days": nxt["days"],
                                          "after": [d.strftime("%Y-%m-%d") for d in nxt["after"]]},
        "curve_to": daily.index[-1].strftime("%Y-%m-%d"),
        "surprises_to": pd.to_datetime(rt.index).max().strftime("%Y-%m-%d"),
        "mu": mu, "sd": sd, "t_needed": lv.trades_for_t(mu, sd), "backtest_trades": int(m.trades),
        "decisions_per_year": int((cal.decision.astype(str).str.lower() == "true")
                                  .groupby(cal.index.year).sum().get(today.year + 1, 8)),
        "cone": lv.cone(mu, sd, 40).round(1).to_dict("list"),
        "ranges": ranges, "now": cmeta["now"],
        "trades": [] if trades.empty else json.loads(trades.reset_index().to_json(orient="records",
                                                                                  date_format="iso")),
        "plan": lv.plan(ref),
    }
    (P / "live.json").write_text(json.dumps(out, indent=2, default=float))
    log.info("live: %d decisions since %s, next %s", len(trades), suite_live_from(), out["next"])
    return out


def suite_live_from():
    from tpshock.strategy.suite import LIVE_FROM
    return LIVE_FROM


def run_all(skip_fetch: bool = False):
    if not skip_fetch:
        fetch()
    fit_term_premium()
    identify_shocks()
    validate_term_premium()
    transmission()
    strategies()
    conditions()
    live()
    from tpshock.site.build import build
    build()
