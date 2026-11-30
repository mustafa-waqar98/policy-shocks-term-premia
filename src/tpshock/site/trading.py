"""Dashboard section 06, 'Can you trade it?': charts and words built from the strategy suite.

The section argues in order: the number (stat tiles for the pre-registered strategy), the track record
(cumulative P&L, with the live zone marked), is it luck (the real strategy against 10,000 shuffles),
every strategy tried (ranked, with the multiple-testing verdict), does it last (by period), how long to
hold, year by year, and the rules that keep it honest. Every sentence with a number is computed here,
so the section stays true as the data updates.
"""

import json
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from tpshock.site import theme
from tpshock.site.build import Z90, _html, _style, _table, _zero, fmt_p

T = theme.LIGHT
MAIN = "rt_sign"
INST = "zero10"
SHOW_PERIODS = ["Before 2008", "2008-2016", "2017 on"]
PERIOD_KEYS = ["rt_sign", "rt_sized", "policy_only", "raw_sign", "walk", "blend", "fred_2y"]
REFERENCE = ["blend", "lookahead", "trend", "always_short"]


def load(P: Path):
    f = P / "strategy_suite.csv"
    if not f.exists():
        return None
    summ = pd.read_csv(f)
    trades = pd.read_csv(P / "strategy_suite_trades.csv", index_col=0, parse_dates=True)
    meta = json.loads((P / "strategy_meta.json").read_text())
    return summ, trades, meta


def _row(summ, key, period="2008 on", inst=INST):
    d = summ[(summ.key == key) & (summ.period == period) & (summ.instrument == inst)]
    return d.iloc[0] if len(d) else None


def _yrs(s):
    ys = [y for y in str(s).split(",") if y]
    return ", ".join(ys[:-1]) + " and " + ys[-1] if len(ys) > 1 else (ys[0] if ys else "")


def verdict(summ, meta):
    r = _row(summ, MAIN)
    allm = _row(summ, MAIN, "All meetings")
    h = r.holm_p
    if h < 0.05:
        bar = "clears the bar for testing many ideas"
    elif h < 0.10:
        bar = "is borderline once you allow for testing many ideas"
    else:
        bar = "doesn't rule out luck once you allow for testing many ideas"
    concentrated = r.rest_bp <= 0.25 * r.total_bp
    flat_all = allm is not None and abs(allm.t) < 1
    if concentrated and flat_all:
        headline = ("Since 2008 the guidance trade has made money, but almost all of it in three years, and counted "
                    "from the 1990s it's roughly flat")
    elif concentrated:
        headline = f"Since 2008 the guidance trade has made money, but almost all of it in three years, and it {bar}"
    else:
        headline = f"Traded in real time, the guidance surprise has made money since 2008, and it {bar}"
    tiles = [
        ("Per trade, since 2008", f"{r.mean_yield_bp:+.1f}bp",
         f"of yield ({r.mean_bp:+.0f}bp of price on a 10-year zero), right {100 * r.hit:.0f}% of the time"),
        ("t-statistic", f"{r.t:.1f}", f"per trade; {r.t_year:.1f} counting each year once"),
        ("Adjusted for testing", "p < 0.01" if h < 0.01 else f"p = {h:.2f}",
         f"Holm, across {meta['n_family']} strategies"),
        ("Without its best 3 years", f"{r.rest_bp / 100:+.0f}%", f"of notional; {_yrs(r.best3_years)} made it all"),
        ("Counted from the 1990s", f"{allm.mean_bp:+.0f}bp" if allm is not None else "n/a",
         f"per trade, t {allm.t:.1f}: no hindsight about where to start" if allm is not None else ""),
        ("Worst drawdown", f"{r.max_dd_bp / 100:.0f}%", "of notional, peak to trough"),
    ]
    return headline, tiles, r


def _series(trades, key, inst=INST, start="2008"):
    t = trades[trades.key == key][inst].loc[start:]
    return t


def fig_cum(trades, summ, meta):
    live = pd.Timestamp(meta["live_from"])
    fig = go.Figure()
    end_x = max(trades.index.max(), live) + pd.DateOffset(months=20)
    fig.add_vrect(x0=live, x1=end_x, fillcolor=T["accent_band"], line_width=0, layer="below")
    fig.add_annotation(x=live, y=0, yref="paper", xanchor="left", yanchor="bottom", xshift=6, yshift=6,
                       showarrow=False, text="<b>Live</b>", align="left",
                       font=dict(size=11, color=T["ink2"]))
    lines = [("always_short", "Benchmark: always short", T["muted"], 1.6),
             ("fred_2y", "Public data only", T["second"], 2.0),
             (MAIN, "Guidance surprise, real time", T["accent"], 2.6)]
    for key, name, colour, w in lines:
        s = _series(trades, key)
        cum = s.cumsum() / 100
        x = [s.index[0] - pd.Timedelta(days=1)] + list(s.index)
        y = [0.0] + list(cum.values)
        fig.add_scatter(x=x, y=y, name=name, mode="lines", line=dict(color=colour, width=w, shape="hv"),
                        hovertemplate="%{y:+.0f}% of notional")
        fig.add_annotation(x=x[-1], y=y[-1], text=f"<b>{y[-1]:+.0f}%</b>" if key == MAIN else f"{y[-1]:+.0f}%",
                           showarrow=False, xanchor="left", xshift=8, font=dict(size=12, color=T["ink"]))
    _zero(fig)
    fig = _style(fig, 400)
    fig.update_layout(margin=dict(r=40))
    fig.update_yaxes(ticksuffix="%", title=dict(text="cumulative excess return, % of notional",
                                                 font=dict(size=11, color=T["muted"])))
    fig.update_xaxes(range=[pd.Timestamp("2007-10-01"), end_x])
    return _html(fig, "fig-trade-cum")


def fig_perm(meta, summ):
    pm = meta["perm"].get(MAIN)
    if not pm:
        return None, None
    r = _row(summ, MAIN)
    edges = np.array(pm["edges"])
    mids = (edges[:-1] + edges[1:]) / 2
    counts = np.array(pm["counts"])
    beat = 100 * (1 - pm["p"])
    fig = go.Figure()
    fig.add_bar(x=mids, y=counts, width=(edges[1] - edges[0]) * 0.86, name="Shuffled",
                marker=dict(color=T["context_soft"], line=dict(width=0)),
                hovertemplate="%{x:+.0f}bp per trade: %{y} of the shuffles<extra></extra>")
    fig.add_vline(x=r.mean_bp, line=dict(color=T["accent"], width=2.5))
    fig.add_annotation(x=r.mean_bp, y=1, yref="paper", xanchor="right", yanchor="top", xshift=-8, showarrow=False,
                       align="right", text=f"<b>The real strategy: {r.mean_bp:+.0f}bp</b><br>"
                       f"better than {beat:.1f}% of {meta['n_perm']:,} shuffles", font=dict(size=12, color=T["ink"]))
    mean_null = float((mids * counts).sum() / counts.sum())
    fig.add_annotation(x=mean_null, y=counts.max(), yshift=14, showarrow=False, text="what luck looks like",
                       font=dict(size=11, color=T["muted"]))
    fig = _style(fig, 300, hover="closest", legend=False, bargap=0)
    fig.update_xaxes(ticksuffix="bp", title=dict(text="average P&L per trade", font=dict(size=11, color=T["muted"])))
    fig.update_yaxes(showticklabels=False, gridcolor="rgba(0,0,0,0)", range=[0, counts.max() * 1.55])
    note = (f"Each grey bar counts shuffles that landed there: the same {int(r.trades)} trades and the same mix of "
            f"long and short positions, assigned to meetings at random. The shuffles average {mean_null:+.0f}bp, not "
            f"zero, because bonds rallied after the typical meeting and every trade pays costs; "
            f"the test is against that.")
    return _html(fig, "fig-trade-perm"), note


def fig_strategies(summ, trades, meta):
    rows = summ[(summ.period == "2008 on") & (summ.instrument == INST)].set_index("key")
    fam = rows[rows.family.astype(str) == "True"].sort_values("t", ascending=False)
    ref = rows.loc[[k for k in REFERENCE if k in rows.index]]
    spacer = " "
    order = list(fam.name) + [spacer] + list(ref.name)
    fig = go.Figure()
    fig.add_vline(x=0, line=dict(color=T["axis"], width=1), layer="below")
    table = []
    for key, r in pd.concat([fam, ref]).iterrows():
        pnl = _series(trades, key)
        se = pnl.std() / np.sqrt(len(pnl)) if len(pnl) > 1 else np.nan
        is_ref = key in REFERENCE
        h = np.inf if is_ref or pd.isna(r.holm_p) else r.holm_p
        contrast = str(r.expect) == "fails"
        colour = T["accent"] if h < 0.05 else T["accent_mid"] if h < 0.10 else T["muted"]
        fill = "rgba(0,0,0,0)" if contrast else colour
        fig.add_scatter(x=[r.mean_bp], y=[r["name"]], mode="markers", showlegend=False,
                        error_x=dict(type="data", array=[Z90 * se], color=colour, thickness=2, width=0),
                        marker=dict(size=11, color=fill,
                                    line=dict(color=colour if contrast else T["surface"], width=2)),
                        hovertemplate=f"<b>{escape(r['name'])}</b><br>{escape(r.idea)}<br>%{{x:+.1f}}bp per trade, "
                                      f"t {r.t:.1f}, {int(r.trades)} trades<extra></extra>")
        adj = "" if is_ref or pd.isna(r.holm_p) else f" · adj. p {fmt_p(r.holm_p)}"
        fig.add_annotation(x=1.0, xref="paper", y=r["name"], xanchor="left", xshift=14, showarrow=False,
                           text=(f"<b>{r.mean_bp:+.0f}</b>" if h < 0.10 else f"{r.mean_bp:+.0f}") +
                           f"  <span style='color:{T['muted']}'>t {r.t:.1f}"
                           f"{'' if pd.isna(r.get('t_year')) else f' · {r.t_year:.1f} by year'}{adj}</span>",
                           font=dict(size=12, color=T["ink"] if h < 0.10 else T["ink2"]))
        table.append([r["name"], int(r.trades), f"{r.mean_bp:+.0f}", f"{r.t:.1f}",
                      "" if pd.isna(r.get("t_year")) else f"{r.t_year:.1f}",
                      "" if pd.isna(r.get("rest_bp")) else f"{r.rest_bp / 100:+.0f}%", f"{100 * r.hit:.0f}%",
                      f"{r.sharpe:.2f}", "" if is_ref else fmt_p(r.perm_p),
                      "" if is_ref else fmt_p(r.holm_p),
                      "" if pd.isna(r.dsr) else f"{r.dsr:.2f}", r.idea])
    fig.add_shape(type="line", xref="paper", x0=-0.55, x1=1.35, yref="y", y0=spacer, y1=spacer,
                  line=dict(color=T["grid"], width=1))
    fig = _style(fig, 34 * len(order) + 70, hover="closest", legend=False)
    fig.update_yaxes(categoryorder="array", categoryarray=order[::-1], gridcolor="rgba(0,0,0,0)",
                     tickfont=dict(color=T["ink"], size=12))
    fig.update_xaxes(ticksuffix="bp", showgrid=True, gridcolor=T["grid"],
                     title=dict(text="average P&L per trade since 2008, 10-year zero, after costs (90% interval)",
                                font=dict(size=11, color=T["muted"])))
    fig.update_layout(margin=dict(l=290, r=300, t=12, b=52))
    tbl = _table(["Strategy", "Trades", "bp per trade", "t", "t, by year", "Without best 3 years", "Right",
                  "Sharpe", "Shuffle p", "Holm p",
                  "Deflated Sharpe", "Idea"], table)
    short = _table(["Strategy", "bp", "t", "Holm p"], [[r[0], r[2], r[3], r[9] or "ref."] for r in table])
    return _html(fig, "fig-trade-all"), tbl, short


def fig_periods(summ):
    """One row per strategy, one dot per period, light to dark blue for earlier to later."""
    names = summ.drop_duplicates("key").set_index("key").name
    keys = [k for k in PERIOD_KEYS if k in names.index]
    labels = [names[k] for k in keys]
    styles = {"Before 2008": dict(color="rgba(0,0,0,0)", line=dict(color=T["muted"], width=2), symbol="circle"),
              "2008-2016": dict(color=T["accent"], line=dict(color=T["surface"], width=1.5), symbol="circle"),
              "2017 on": dict(color=T["ink"], line=dict(color=T["surface"], width=1.5), symbol="diamond"),
              "Live (after the research)": dict(color=T["second"], line=dict(color=T["surface"], width=1.5),
                                                symbol="star")}
    periods = [p for p in styles if not summ[(summ.period == p) & (summ.instrument == INST)].empty]
    fig = go.Figure()
    fig.add_vline(x=0, line=dict(color=T["axis"], width=1), layer="below")
    for k, lab in zip(keys, labels, strict=True):
        v = [_row(summ, k, p).mean_bp for p in periods if _row(summ, k, p) is not None]
        fig.add_scatter(x=[min(v), max(v)], y=[lab, lab], mode="lines", showlegend=False, hoverinfo="skip",
                        line=dict(color=T["grid"], width=3))
    for p in periods:
        xs, ys, ns = [], [], []
        for k, lab in zip(keys, labels, strict=True):
            r = _row(summ, k, p)
            if r is not None:
                xs.append(r.mean_bp)
                ys.append(lab)
                ns.append(int(r.trades))
        fig.add_scatter(x=xs, y=ys, mode="markers", name=p, marker=dict(size=11, **styles[p]), customdata=ns,
                        hovertemplate=f"{p}: %{{x:+.0f}}bp per trade, %{{customdata}} trades<extra></extra>")
    fig = _style(fig, 44 * len(keys) + 90, hover="closest")
    fig.update_yaxes(categoryorder="array", categoryarray=labels[::-1], gridcolor="rgba(0,0,0,0)",
                     tickfont=dict(color=T["ink"], size=12))
    fig.update_xaxes(ticksuffix="bp", showgrid=True, gridcolor=T["grid"])
    fig.update_layout(margin=dict(l=210, r=20, t=40, b=36), legend=dict(y=1.04))
    rows = []
    for k, lab in zip(keys, labels, strict=True):
        cells = []
        for p in periods:
            r = _row(summ, k, p)
            cells.append("" if r is None else _signed(r.mean_bp))
        rows.append([lab, *cells])
    short = _table(["Strategy", *[p.replace(" (after the research)", "") for p in periods]], rows)
    return _html(fig, "fig-trade-periods"), short


def fig_hold(meta):
    hc = pd.DataFrame(meta["hold_curve"])
    x = [f"{h} days" for h in hc.hold]
    fig = go.Figure()
    fig.add_bar(x=x, y=hc.mean_bp, width=0.42, showlegend=False,
                marker=dict(color=[T["accent"] if h == meta["hold"] else T["accent_soft"] for h in hc.hold],
                            line=dict(width=0)),
                customdata=np.column_stack([hc.t, hc.trades]),
                hovertemplate="Held %{x}: %{y:+.0f}bp per trade, t %{customdata[0]:.1f}, %{customdata[1]} trades"
                              "<extra></extra>")
    for xi, r in zip(x, hc.itertuples(), strict=True):
        fig.add_annotation(x=xi, y=r.mean_bp, yshift=12 if r.mean_bp >= 0 else -12, showarrow=False,
                           text=f"{_signed(r.mean_bp)}<br><span style='color:{T['muted']}'>t {r.t + 0:.1f}</span>",
                           font=dict(size=11, color=T["ink"]), yanchor="bottom" if r.mean_bp >= 0 else "top")
    _zero(fig)
    fig = _style(fig, 300, hover="closest", legend=False, barcornerradius=3)
    fig.update_yaxes(ticksuffix="bp", rangemode="tozero")
    fig.update_xaxes(type="category")
    fig.update_layout(margin=dict(t=30))
    return _html(fig, "fig-trade-hold")


def _signed(v, digits=0):
    """'+12', '-3', and '0' rather than '-0'."""
    v = round(float(v), digits)
    return f"{v:+.{digits}f}" if v != 0 else f"{0:.{digits}f}"


def fig_years(trades):
    s = _series(trades, MAIN)
    yr = s.groupby(s.index.year).sum() / 100
    n = s.groupby(s.index.year).size()
    fig = go.Figure()
    fig.add_bar(x=yr.index.astype(str), y=yr.values, width=0.5, showlegend=False,
                marker=dict(color=[T["accent"] if v > 0 else T["context_soft"] for v in yr.values], line=dict(width=0)),
                customdata=n.values,
                hovertemplate="%{x}: %{y:+.1f}% of notional, %{customdata} trades<extra></extra>")
    _zero(fig)
    fig = _style(fig, 300, hover="closest", legend=False, barcornerradius=3)
    fig.update_yaxes(ticksuffix="%")
    fig.update_xaxes(type="category", tickangle=0, nticks=10)
    fig.update_layout(margin=dict(t=20))
    pos = int((yr > 0).sum())
    top3 = yr.sort_values(ascending=False).head(3)
    share = 100 * top3.sum() / yr.sum() if yr.sum() > 0 else np.nan
    best = ", ".join(map(str, top3.index))
    if share > 100:
        lump = (f"The best three years ({best}) made more than the whole total; the other {len(yr) - 3} years net to a "
                f"small loss.")
    else:
        lump = f"The best three years ({best}) made {share:.0f}% of the total."
    note = (f"Up in {pos} of {len(yr)} years. {lump} The edge is real on average but lumpy: it pays in years when the "
            f"rate outlook moved a lot, and gives some back in quiet ones.")
    return _html(fig, "fig-trade-years"), note


CHECKLIST = [
    ("Real-time signal", "The guidance surprise is re-estimated at each meeting using only that meeting and earlier "
     "ones. The research version uses all meetings to 2026, so a 2010 trade would have used 2020s information."),
    ("Known at the close", "Every signal uses only what was known by the meeting-day close: the 30-minute surprises "
     "(known by about 2:30pm), that day's closing yields, and Fed holdings from two months earlier."),
    ("Past-only scaling", "Any size, threshold or median is estimated on earlier meetings only."),
    ("Excess returns, net of costs", "Each trade earns its return minus the T-bill, so carry and roll-down the "
     "curve already priced are netted out; 0.25bp of yield is charged on each side."),
    ("One trade at a time", "A strategy can't open a new trade while one is still running."),
    ("Fixed before running", "The 20-day hold, the costs and every rule were fixed in advance. Only the walk-forward "
     "strategy picks a parameter, and it picks from finished trades."),
    ("Every strategy shown", "Failures and contrasts included, and the p-values adjusted for testing them all."),
    ("A live test", "Meetings from December 2026 on are the only truly out-of-sample results; they fill in "
     "automatically."),
]


def section(P: Path):
    data = load(P)
    if data is None:
        return None
    summ, trades, meta = data
    headline, tiles, main = verdict(summ, meta)
    perm_fig, perm_note = fig_perm(meta, summ)
    all_fig, all_table, all_short = fig_strategies(summ, trades, meta)
    periods_fig, periods_short = fig_periods(summ)
    years_fig, years_note = fig_years(trades)
    look = _row(summ, "lookahead")
    pub = _row(summ, "fred_2y")
    hc = {r["hold"]: r for r in meta["hold_curve"]}
    return {
        "headline": headline, "tiles": tiles,
        "fig_cum": fig_cum(trades, summ, meta), "fig_perm": perm_fig, "perm_note": perm_note,
        "fig_all": all_fig, "all_table": all_table, "all_short": all_short,
        "fig_periods": periods_fig, "periods_short": periods_short,
        "fig_hold": fig_hold(meta), "fig_years": years_fig, "years_note": years_note, "checklist": CHECKLIST,
        "main": main, "look_bp": look.mean_bp if look is not None else None, "pub": pub, "meta": meta,
        "hold5": hc.get(5), "hold10": hc.get(10), "hold60": hc.get(60),
        "pre": _row(summ, MAIN, "Before 2008"), "allm": _row(summ, MAIN, "All meetings"),
        "trend": _row(summ, "trend"),
    }
