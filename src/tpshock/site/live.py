"""Dashboard page 'Live': the next meeting and the live record, judged honestly.

The page argues in order: where things stand (next decision, market state, how fresh the data is, the
record so far), what one meeting can and can't tell you (ranges, not point forecasts), how the live record
will be judged (two cones: edge real vs no edge), every live decision, and the registered plan.
"""

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go

from tpshock.site import theme
from tpshock.site.build import _html, _style, _table

T = theme.LIGHT
GH = "https://github.com/mustafa-waqar98/policy-shocks-term-premia"


def load(P: Path):
    f = P / "live.json"
    return json.loads(f.read_text()) if f.exists() else None


def _d(s, fmt="%d %b %Y"):
    """Dates without a leading zero on the day: 9 Dec, Wednesday 9 December."""
    t = pd.Timestamp(s)
    return t.strftime(fmt.replace("%d", str(t.day)))


def fig_ranges(L):
    """One meeting: the 20-day term premium move after a hawkish guidance surprise of three sizes, with the
    90% range of past outcomes. Two rows per size: markets like now, and all meetings since 2008."""
    R = L["ranges"]
    vol = L["now"].get("vol_high")
    state = "volatile" if vol else "calm"
    groups = [("now", f"In {state} markets, like now", T["accent"]), ("all", "All meetings since 2008", T["muted"])]
    sizes = [("typical", "Typical surprise"), ("big", "Big"), ("very big", "Very big")]
    fig = go.Figure()
    fig.add_vline(x=0, line=dict(color=T["axis"], width=1), layer="below")
    ylabels = []
    for key, lab in sizes:
        sz = R["all"]["rows"][key]["size"]
        for g, gname, colour in groups:
            if g not in R:
                continue
            r = R[g]["rows"][key]
            y = f"<b>{lab}</b> ({sz:.0f}bp)<br><span style='color:{T['muted']}'>{gname}</span>"
            ylabels.append(y)
            fig.add_scatter(x=[r["lo"], r["hi"]], y=[y, y], mode="lines", showlegend=False, hoverinfo="skip",
                            line=dict(color=T["accent_soft"] if g == "now" else T["context_soft"], width=10))
            fig.add_scatter(x=[r["mid"]], y=[y], mode="markers", showlegend=False,
                            marker=dict(size=12, color=colour, line=dict(color=T["surface"], width=2)),
                            hovertemplate=f"{lab} hawkish surprise ({sz:.0f}bp), {gname.lower()}:<br>"
                                          f"average {r['mid']:+.0f}bp, 90% of outcomes between {r['lo']:+.0f} "
                                          f"and {r['hi']:+.0f}bp<extra></extra>")
            fig.add_annotation(x=r["hi"], y=y, xanchor="left", xshift=10, showarrow=False,
                               text=f"<b>{r['mid']:+.0f}bp</b> <span style='color:{T['muted']}'>"
                                    f"({r['lo']:+.0f} to {r['hi']:+.0f})</span>",
                               font=dict(size=12, color=T["ink"]))
    fig = _style(fig, 330, hover="closest", legend=False)
    fig.update_yaxes(categoryorder="array", categoryarray=ylabels[::-1], gridcolor="rgba(0,0,0,0)",
                     tickfont=dict(color=T["ink"], size=12))
    fig.update_xaxes(ticksuffix="bp", showgrid=True, gridcolor=T["grid"], zeroline=False,
                     title=dict(text="change in the 10-year term premium over the next 20 trading days",
                                font=dict(size=11, color=T["muted"])))
    fig.update_layout(margin=dict(l=210, r=170, t=10, b=50))
    rows = [[f"{lab} ({R['all']['rows'][k]['size']:.0f}bp)", gname, f"{R[g]['rows'][k]['mid']:+.0f}",
             f"{R[g]['rows'][k]['lo']:+.0f} to {R[g]['rows'][k]['hi']:+.0f}"]
            for k, lab in sizes for g, gname, _ in groups if g in R]
    table = _table(["Hawkish surprise", "Meetings", "Average, bp", "90% of outcomes, bp"], rows)
    return _html(fig, "fig-live-ranges"), table


def fig_cone(L):
    c = pd.DataFrame(L["cone"])
    c[["real_mid", "real_lo", "real_hi", "zero_lo", "zero_hi"]] /= 100      # % of notional
    fig = go.Figure()
    fig.add_scatter(x=list(c.n) + list(c.n[::-1]), y=list(c.real_hi) + list(c.real_lo[::-1]), fill="toself",
                    fillcolor=T["accent_band"], line=dict(width=0), hoverinfo="skip",
                    name="If the backtest's edge is real")
    for col, show in (("zero_hi", True), ("zero_lo", False)):
        fig.add_scatter(x=c.n, y=c[col], mode="lines", line=dict(color=T["muted"], width=1.5, dash="dash"),
                        name="If there is no edge", showlegend=show, hoverinfo="skip")
    fig.add_scatter(x=c.n, y=c.real_mid, mode="lines", line=dict(color=T["accent"], width=1.5, dash="dot"),
                    showlegend=False, hovertemplate="after %{x} trades, if the edge is real: %{y:+.0f}%<extra></extra>")
    fig.add_scatter(x=c.n, y=0 * c.n, mode="lines", line=dict(color=T["muted"], width=1.5, dash="dot"),
                    showlegend=False, hoverinfo="skip")
    done = [t for t in L["trades"] if t.get("source") == "official" and t.get("zero10") is not None
            and t.get("status") in ("closed", "open")]
    xs, ys = [0], [0.0]
    for t in done:
        xs.append(xs[-1] + 1)
        ys.append(ys[-1] + t["zero10"] / 100)
    fig.add_scatter(x=xs, y=ys, mode="lines+markers", name="Live record",
                    line=dict(color=T["ink"], width=2.5), marker=dict(size=8, color=T["ink"]),
                    hovertemplate="after %{x} live trades: %{y:+.1f}% of notional<extra></extra>")
    fig.add_annotation(x=xs[-1], y=ys[-1], xanchor="left", yanchor="bottom", xshift=6, yshift=6, showarrow=False,
                       text=f"<b>Now: {len(done)} live trade{'s' if len(done) != 1 else ''}</b>",
                       font=dict(size=12, color=T["ink"]))
    n_fail = 24
    lo = float(c.real_lo[c.n == n_fail].iloc[0])
    fig.add_scatter(x=[n_fail], y=[lo], mode="markers", showlegend=False,
                    marker=dict(size=10, symbol="x-thin", line=dict(color=T["ink2"], width=2)),
                    hovertemplate=f"Failure line: below {lo:+.0f}% after {n_fail} trades<extra></extra>")
    fig.add_annotation(x=n_fail, y=lo, xanchor="left", yanchor="top", xshift=8, showarrow=False, align="left",
                       text=f"Failure line: below <b>{lo:+.0f}%</b><br>after {n_fail} trades",
                       font=dict(size=11, color=T["ink2"]))
    years = L["decisions_per_year"]
    end = c.iloc[-1]
    fig.add_annotation(x=end.n, y=end.real_hi, xanchor="right", yanchor="bottom", showarrow=False,
                       text="if the edge is real", font=dict(size=11, color=T["accent"]))
    fig.add_annotation(x=end.n, y=end.zero_lo, xanchor="right", yanchor="top", showarrow=False,
                       text="if there is no edge", font=dict(size=11, color=T["muted"]))
    fig = _style(fig, 400, hover="closest")
    fig.update_yaxes(ticksuffix="%", title=dict(text="cumulative P&L, % of notional (10-year zero)",
                                                font=dict(size=11, color=T["muted"])))
    fig.update_xaxes(range=[-0.5, end.n + 0.5], title=dict(
        text=f"number of live trades (about {years} a year)", font=dict(size=11, color=T["muted"])))
    return _html(fig, "fig-live-cone"), lo, n_fail


def trades_table(L):
    if not L["trades"]:
        return None
    rows = []
    for t in L["trades"]:
        mv = (f"{t['y2']:+.0f} / {t['y10']:+.0f} / {t['tp10']:+.0f}" if t.get("y10") is not None
              and t.get("y2") is not None else "")
        sur = "" if t.get("path_bp") is None else f"{t['path_bp']:+.1f}bp" + (
            " (provisional)" if t.get("source") == "provisional" else "")
        pos = "" if t.get("signal") is None else ("Short" if t["signal"] < 0 else "Long")
        pnl = "" if t.get("zero10") is None else f"{t['zero10']:+.0f}bp"
        vol = "" if t.get("volatile") is None else ("Volatile" if t["volatile"] else "Calm")
        rows.append([_d(t["date"]), mv, vol, sur, pos, t.get("status", ""), pnl])
    return _table(["Decision", "2y / 10y / term premium on the day, bp", "Market", "Guidance surprise",
                   "Position", "Status", "P&L, bp of price"], rows)


def section(P: Path):
    L = load(P)
    if L is None:
        return None
    ranges, ranges_table = fig_ranges(L)
    cone, fail_lo, n_fail = fig_cone(L)
    nxt = L.get("next")
    R = L["ranges"]
    vol = L["now"].get("vol_high")
    g = "now" if "now" in R else "all"
    official = [t for t in L["trades"] if t.get("source") == "official" and t.get("zero10") is not None]
    years_needed = L["t_needed"] / max(L["decisions_per_year"], 1)
    tiles = [
        ("Next decision", _d(nxt["date"], "%d %b") if nxt else "Not scheduled",
         (f"in {nxt['days']} days" if nxt["days"] > 1 else "tomorrow" if nxt["days"] == 1 else "today")
         if nxt else "2027 calendar not loaded"),
        ("Bond market now", "Volatile" if vol else "Calm" if vol is not None else "Unknown",
         "the state where the effect has been strongest" if vol else "the state where it has been weakest"),
        ("Official surprise data", f"to {_d(L['surprises_to'], '%d %b')}",
         "published about two months after each meeting"),
        ("Live record", f"{len(official)} trade{'s' if len(official) != 1 else ''}",
         f"registered {_d(L['plan']['registered'])}"),
    ]
    p = L["plan"]
    rules = [
        ("The trade", p["strategies"]["main"]["rule"]),
        ("The signal", p["strategies"]["main"]["signal"]),
        ("Costs", f"{p['strategies']['main']['cost_bp_yield_per_side']}bp of yield on the way in and again on the "
                  f"way out."),
        ("A second, labelled test", p["strategies"]["volatile_only"]["rule"] + " " +
         p["strategies"]["volatile_only"]["status"]),
        ("Data", p["signal_source"]),
        ("When it fails", p["judging"]["failure_rule"]),
        ("What never happens", p["judging"]["never"]),
    ]
    return {
        "tiles": tiles, "fig_ranges": ranges, "ranges_table": ranges_table, "fig_cone": cone,
        "fail_lo": fail_lo, "n_fail": n_fail, "table": trades_table(L), "rules": rules,
        "next": nxt, "next_long": _d(nxt["date"], "%A %d %B") if nxt else None,
        "after": [_d(d, "%d %b") for d in nxt["after"]] if nxt else [],
        "R": R[g], "R_all": R["all"], "vol": vol, "sizes": R["sizes"], "t_needed": L["t_needed"],
        "years_needed": years_needed, "per_year": L["decisions_per_year"], "mu_yield": L["mu"] / 10,
        "sd_yield": L["sd"] / 10, "curve_to": _d(L["curve_to"]), "plan_url": f"{GH}/commits/main/data/reference/"
        "live_plan.json", "prov_url": f"{GH}/blob/main/data/reference/live_surprises.csv",
        "registered": _d(p["registered"]),
    }
