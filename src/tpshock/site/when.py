"""Dashboard page 'When': when does the guidance effect show up?

The page argues in order: the headline (the condition that matters most, chosen by the data), the story in
one chart (the main strategy's P&L earned at volatile meetings vs calm ones), the dose-response check
(thirds of volatility), every condition tried with the multiple-testing verdict, and where markets are now.
Every sentence with a number is computed here, so the page stays true as the data updates.
"""

import json
from html import escape
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from tpshock.site import theme
from tpshock.site.build import Z90, _html, _style, _table, _zero, fmt_p

T = theme.LIGHT


def load(P: Path):
    f = P / "conditions.csv"
    if not f.exists():
        return None
    tab = pd.read_csv(f, index_col=0)
    per = pd.read_csv(P / "conditions_meetings.csv", index_col=0, parse_dates=True)
    meta = json.loads((P / "conditions_meta.json").read_text())
    return tab, per, meta


def _runs(flags: pd.Series):
    """Contiguous stretches where flags is True, as (first date, last date)."""
    out, start, prev = [], None, None
    for d, v in flags.items():
        if v is True or v == 1 or v == "True":
            start = start or d
            prev = d
        elif start is not None:
            out.append((start, prev))
            start = None
    if start is not None:
        out.append((start, prev))
    return out


def _is_true(v):
    return v is True or v == 1 or v == "True" or v == 1.0


def fig_story(per):
    """Cumulative P&L of the main strategy, split by the state of the bond market at each meeting."""
    d = per[["pnl", "vol_high"]].dropna(subset=["pnl"]).copy()
    d["volatile"] = d.vol_high.map(_is_true)
    fig = go.Figure()
    for a, b in _runs(d.volatile):
        fig.add_vrect(x0=a - pd.Timedelta(days=10), x1=b + pd.Timedelta(days=28), fillcolor=T["accent_band"],
                      line_width=0, layer="below")
    start = d.index[0] - pd.Timedelta(days=1)
    lines = [(False, "Meetings in calm markets", T["muted"], 2.0), (True, "Meetings in volatile markets",
                                                                     T["accent"], 2.8)]
    ends = {}
    for flag, name, colour, w in lines:
        s = d.pnl.where(d.volatile == flag, 0.0)
        cum = s.cumsum() / 100
        x, y = [start] + list(cum.index), [0.0] + list(cum.values)
        n = int((d.volatile == flag).sum())
        fig.add_scatter(x=x, y=y, name=name, mode="lines", line=dict(color=colour, width=w, shape="hv"),
                        hovertemplate=f"{name}: %{{y:+.0f}}% of notional<extra></extra>")
        ends[flag] = (x[-1], y[-1], n)
    for flag, (x, y, n) in ends.items():
        label = "volatile" if flag else "calm"
        fig.add_annotation(x=x, y=y, xanchor="left", xshift=8, showarrow=False, align="left",
                           text=(f"<b>{y:+.0f}%</b>" if flag else f"{y:+.0f}%") +
                           f"<br><span style='color:{T['muted']}'>{n} {label} meetings</span>",
                           font=dict(size=12, color=T["ink"]))
    _zero(fig)
    fig = _style(fig, 400, hover="closest")
    fig.update_layout(margin=dict(r=130))
    fig.update_yaxes(ticksuffix="%", title=dict(text="cumulative excess return, % of notional",
                                                font=dict(size=11, color=T["muted"])))
    fig.update_xaxes(range=[pd.Timestamp("2007-10-01"), d.index[-1] + pd.DateOffset(months=3)])
    calm_tot, vol_tot = ends[False][1], ends[True][1]
    table = _table(["", "Meetings", "Total, % of notional", "Average per trade, bp"],
                   [[name, ends[flag][2], f"{ends[flag][1]:+.0f}", f"{d.pnl[d.volatile == flag].mean():+.0f}"]
                    for flag, name, *_ in lines])
    return _html(fig, "fig-when-story"), table, vol_tot, calm_tot


def fig_terciles(meta):
    t = meta["vol_terciles"]
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.14, subplot_titles=(
        "Term premium response, bp per 10bp surprise", "Trade P&L, bp per trade"))
    labels = [x["label"].replace(" third", "<br>third") for x in t]
    colours = [T["context_soft"], T["context_soft"], T["accent"]]
    for col, (k, se) in enumerate([("tp", "tp_se"), ("pnl", "pnl_se")], start=1):
        vals = [x[k] for x in t]
        fig.add_bar(x=labels, y=vals, marker=dict(color=colours, line=dict(width=0)), width=0.55, showlegend=False,
                    error_y=dict(type="data", array=[Z90 * x[se] for x in t], color=T["axis"], thickness=1.5,
                                 width=0),
                    customdata=[[x["n"]] for x in t],
                    hovertemplate="%{x}: %{y:+.0f}bp, %{customdata[0]} meetings<extra></extra>", row=1, col=col)
        for lab, v, x in zip(labels, vals, t, strict=True):
            fig.add_annotation(x=lab, y=v + (Z90 * x[se] if v >= 0 else -Z90 * x[se]), text=f"<b>{v:+.0f}</b>",
                               showarrow=False, yshift=10 if v >= 0 else -10, font=dict(size=12, color=T["ink"]),
                               row=1, col=col)
        fig.add_hline(y=0, line=dict(color=T["axis"], width=1), row=1, col=col)
    fig = _style(fig, 340, hover="closest", legend=False, barcornerradius=3)
    fig.update_yaxes(ticksuffix="bp")
    for a in fig.layout.annotations:
        if a.text and "per" in a.text:
            a.font = dict(size=12, color=T["ink2"])
    table = _table(["Bond volatility at the meeting", "Meetings", "Term premium response, bp per 10bp",
                    "Trade P&L, bp per trade"],
                   [[x["label"], x["n"], f"{x['tp']:+.0f}", f"{x['pnl']:+.0f}"] for x in t])
    return _html(fig, "fig-when-terciles"), table, t


def fig_conditions(tab, meta):
    """Every condition: the two states side by side, for the response (left) and the trade (right)."""
    order = list(tab.sort_values("tp_holm").index)
    fig = make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.03, column_widths=[0.5, 0.5],
                        subplot_titles=("Term premium response, bp per 10bp surprise", "Trade P&L, bp per trade"))
    ticks = []
    for key in order:
        r = tab.loc[key]
        strong = r.tp_holm < 0.05
        pv = f"adj. p {fmt_p(r.tp_holm)}"
        ticks.append(f"<b>{escape(r['name'])}</b> <span style='color:{T['ink'] if strong else T['muted']}'>"
                     f"{'<b>' + pv + '</b>' if strong else pv}</span><br>"
                     f"<span style='color:{T['accent']}'>&#9679;</span> "
                     f"{escape(r.on)}  <span style='color:{T['muted']}'>&#9675;</span> {escape(r.off)}")
    ylab = {k: t for k, t in zip(order, ticks, strict=True)}
    for col, (on, off, se_on, se_off, n_on, n_off, p) in enumerate([
            ("tp_on", "tp_off", "tp_on_se", "tp_off_se", "n_on", "n_off", "tp_holm"),
            ("pnl_on", "pnl_off", "pnl_on_se", "pnl_off_se", "tn_on", "tn_off", "pnl_holm")], start=1):
        for key in order:
            r = tab.loc[key]
            fig.add_scatter(x=[r[on], r[off]], y=[ylab[key]] * 2, mode="lines", showlegend=False, hoverinfo="skip",
                            line=dict(color=T["grid"], width=3), row=1, col=col)
        for state, xcol, secol, ncol, fill, line in (
                ("on", on, se_on, n_on, T["accent"], T["surface"]),
                ("off", off, se_off, n_off, "rgba(0,0,0,0)", T["ink2"])):
            xs = [tab.loc[k, xcol] for k in order]
            fig.add_scatter(
                x=xs, y=[ylab[k] for k in order], mode="markers", showlegend=False,
                marker=dict(size=12, color=fill, line=dict(color=line, width=2)),
                error_x=dict(type="data", array=[Z90 * tab.loc[k, secol] for k in order], width=0, thickness=1.2,
                             color=T["accent"] if state == "on" else T["axis"]),
                customdata=[[tab.loc[k, state], int(tab.loc[k, ncol]), fmt_p(tab.loc[k, p])] for k in order],
                hovertemplate="%{customdata[0]}: %{x:+.0f}bp, %{customdata[1]} meetings<br>"
                              "difference adj. p %{customdata[2]}<extra></extra>", row=1, col=col)
        fig.add_vline(x=0, line=dict(color=T["axis"], width=1), layer="below", row=1, col=col)
    fig = _style(fig, 62 * len(order) + 80, hover="closest", legend=False)
    fig.update_yaxes(categoryorder="array", categoryarray=[ylab[k] for k in order][::-1],
                     gridcolor="rgba(0,0,0,0)", tickfont=dict(color=T["ink"], size=12))
    fig.update_xaxes(ticksuffix="bp", showgrid=True, gridcolor=T["grid"])
    fig.update_layout(margin=dict(l=250, t=44))
    for a in fig.layout.annotations:
        a.font = dict(size=12, color=T["ink2"])
    rows = []
    for key in order:
        r = tab.loc[key]
        rows.append([f"{r['name']}: {r.on} vs {r.off}", f"{int(r.n_on)} / {int(r.n_off)}",
                     f"{r.tp_on:+.0f} / {r.tp_off:+.0f}", fmt_p(r.tp_holm),
                     f"{r.pnl_on:+.0f} / {r.pnl_off:+.0f}", fmt_p(r.pnl_holm)])
    table = _table(["Condition", "Meetings", "Response, bp per 10bp", "Adj. p", "Trade, bp", "Adj. p"], rows)
    short = _table(["Condition", "Response", "Adj. p"],
                   [[f"{tab.loc[k, 'name']}: {tab.loc[k, 'on']} vs {tab.loc[k, 'off']}",
                     f"{tab.loc[k, 'tp_on']:+.0f} vs {tab.loc[k, 'tp_off']:+.0f}", fmt_p(tab.loc[k, 'tp_holm'])]
                    for k in order])
    return _html(fig, "fig-when-all"), table, short


def now_tiles(tab, meta):
    tiles = []
    for key, r in tab.iterrows():
        state = meta["now"].get(key)
        if state is None:
            continue
        lab = r.on if state else r.off
        tp = r.tp_on if state else r.tp_off
        tiles.append({"name": r["name"], "state": lab, "tp": tp, "strong": bool(r.tp_holm < 0.05),
                      "key": key})
    tiles.sort(key=lambda x: (not x["strong"], x["name"]))
    return tiles


def section(P: Path):
    data = load(P)
    if data is None:
        return None
    tab, per, meta = data
    best = tab.sort_values("tp_holm").iloc[0]
    best_key = tab.sort_values("tp_holm").index[0]
    story, story_table, vol_tot, calm_tot = fig_story(per)
    terc, terc_table, t = fig_terciles(meta)
    allf, all_table, all_short = fig_conditions(tab, meta)
    v = tab.loc["vol_high"]

    if best_key == "vol_high" and best.tp_holm < 0.05:
        headline = "It has worked when the bond market was already volatile, and barely at all when calm"
    elif best.tp_holm < 0.05:
        headline = f"It depends most on {best['name'].lower()}"
    else:
        headline = "No single condition clearly decides when it works"

    sub = pd.to_datetime(per.index)
    calm_17 = per.loc["2016":"2019"].vol_high.map(_is_true)
    overlap = {k: float((per.vol_high.map(_is_true) & per[k].map(_is_true)).sum()
                        / max(per.vol_high.map(_is_true).sum(), 1)) for k in ("qe", "zlb", "hiking")}
    now_vol = meta["now"].get("vol_high")
    vh = per.vol_high.map(_is_true)
    by_year = vh.groupby(per.index.year).mean()
    vol_years = [int(y) for y, v in by_year.items() if v >= 0.75]
    spans, start, prev = [], None, None
    for y in vol_years:
        if start is None:
            start = prev = y
        elif y == prev + 1:
            prev = y
        else:
            spans.append((start, prev))
            start = prev = y
    if start is not None:
        spans.append((start, prev))
    episodes = [f"{a}" if a == b else f"{a}-{str(b)[-2:]}" for a, b in spans]
    return {
        "headline": headline, "fig_story": story, "story_table": story_table,
        "vol_tot": vol_tot, "calm_tot": calm_tot, "fig_terc": terc, "terc_table": terc_table, "terc": t,
        "fig_all": allf, "all_table": all_table, "all_short": all_short, "now": now_tiles(tab, meta),
        "v": v, "overall_tp": meta["overall_tp"], "overall_pnl": meta["overall_pnl"],
        "asof": pd.Timestamp(meta["asof"]).strftime("%d %b %Y"),
        "calm_1619": float(1 - calm_17.mean()) if len(calm_17) else None, "n_conditions": len(tab),
        "overlap": overlap, "now_vol": now_vol, "first_year": int(sub.min().year),
        "best_holm": float(best.tp_holm), "episodes": episodes,
    }
