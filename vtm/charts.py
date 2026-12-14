"""Plotly figures for the interface. They only draw the frames made in time_machine.py
and model_senses.py; no numbers are computed here."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from . import config as C

DASHES = {"Ridge": "dot", "Random Forest": "solid", "SVR": "dash", "ANN (MLP)": "dashdot", "LSTM": "longdash"}
FONT = dict(family="Inter, Segoe UI, Arial, sans-serif", color=C.COLORS["text"], size=13)
PLOT_BG = "rgba(9,22,40,0.0)"
GRID = "rgba(122,186,230,0.10)"
CONFIG = {"displayModeBar": False, "responsive": True}          # passed to st.plotly_chart


def _rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r},{g},{b},{alpha})"


def _layout(fig: go.Figure, height: int, ytitle: str, xtitle: str | None = None) -> go.Figure:
    fig.update_layout(
        height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor=PLOT_BG, font=FONT,
        margin=dict(l=70, r=24, t=56, b=50), hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, bgcolor="rgba(0,0,0,0)",
                    font=dict(size=12)),
        hoverlabel=dict(bgcolor="#0B1A2E", bordercolor=C.COLORS["cyan"], font=dict(family=FONT["family"], size=12)),
        transition=dict(duration=550, easing="cubic-in-out"),
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, title=xtitle, linecolor=GRID, showspikes=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, title=ytitle, rangemode="tozero", linecolor=GRID)
    return fig


def time_machine_figure(history: pd.DataFrame, estimates: pd.DataFrame, periods: pd.DataFrame,
                        fluid: str, window: tuple, cursor=None, spotlight: str | None = None,
                        height: int = 520) -> go.Figure:
    """Measured volume, exported model estimates and the training / validation / test periods.

    `spotlight` draws one model emphasised with a glow; the others stay visible but thinner.
    Without it, the model selected on validation is emphasised (the original behaviour).
    """
    fig = go.Figure()
    shade = {"train": "rgba(143,163,188,0.07)", "val": "rgba(255,159,67,0.07)", "test": "rgba(79,209,232,0.06)"}
    w0, w1 = pd.Timestamp(window[0]), pd.Timestamp(window[1])
    for _, p in periods.iterrows():
        x0, x1 = max(p["min"], w0), min(p["max"] + pd.Timedelta(days=1), w1)
        if x0 < x1:
            fig.add_vrect(x0=x0, x1=x1, fillcolor=shade[p["set"]], line_width=0, layer="below",
                          annotation_text=p["period"].upper(), annotation_position="top left",
                          annotation_font=dict(color=C.COLORS["muted"], size=11))
    if w0 <= C.TEST_START <= w1:
        fig.add_vline(x=C.TEST_START, line=dict(color=C.COLORS["cyan"], width=2, dash="dash"))
        fig.add_annotation(x=C.TEST_START, y=1.0, yref="paper", xanchor="left", yanchor="bottom",
                           text="  1 Jul 2015: models frozen", showarrow=False,
                           font=dict(color=C.COLORS["cyan"], size=12))

    for model, g in estimates.groupby("model", sort=False):
        sel = bool(g["selected"].iloc[0])
        emph = (model == spotlight) if spotlight else sel
        color = C.MODEL_COLORS[model]
        if emph:                                         # soft glow under the emphasised model
            fig.add_trace(go.Scatter(x=g["date"], y=g["estimate"], mode="lines", showlegend=False,
                                     hoverinfo="skip", line=dict(color=_rgba(color, 0.22), width=9)))
        fig.add_trace(go.Scatter(
            x=g["date"], y=g["estimate"], mode="lines",
            name=f"{model}{' (selected)' if sel else ''}",
            line=dict(color=color, width=2.8 if emph else 1.2, dash="solid" if emph else DASHES[model]),
            opacity=1.0 if emph else 0.55,
            hovertemplate="%{y:,.1f} Sm³"))
    fig.add_trace(go.Scatter(
        x=history["date"], y=history["actual"], mode="lines", name="Measured",
        line=dict(color=C.COLORS["actual"], width=1.9), hovertemplate="%{y:,.1f} Sm³"))
    if cursor is not None:
        fig.add_vline(x=pd.Timestamp(cursor), line=dict(color=C.COLORS["amber"], width=2))
    fig.update_xaxes(range=[w0, w1])
    return _layout(fig, height, f"Daily {C.FLUIDS[fluid].lower()} volume (Sm³)")


def day_bars(snapshot: dict, fluid: str) -> go.Figure:
    names = list(snapshot["estimates"])
    vals = [snapshot["estimates"][n] for n in names]
    colors = [C.MODEL_COLORS[n] for n in names]
    fig = go.Figure(go.Bar(x=vals, y=names, orientation="h", marker_color=colors,
                           hovertemplate="%{x:,.1f} Sm³<extra></extra>",
                           text=[f"{v:,.0f}" for v in vals], textposition="outside"))
    fig.add_vline(x=snapshot["actual"], line=dict(color=C.COLORS["actual"], width=2.5),
                  annotation_text=f"Measured {snapshot['actual']:,.0f} Sm³",
                  annotation_font=dict(color=C.COLORS["actual"]))
    fig = _layout(fig, 300, "", f"Daily {C.FLUIDS[fluid].lower()} volume (Sm³)")
    fig.update_layout(hovermode="closest", showlegend=False)
    fig.update_yaxes(autorange="reversed", rangemode=None)
    fig.update_xaxes(rangemode="tozero")
    return fig


def parity_figure(frame: pd.DataFrame, spotlight: str, fluid: str) -> go.Figure:
    """Measured volume against each model's exported estimate on the test days.
    The spotlight model is coloured; the others are drawn faintly for context."""
    fig = go.Figure()
    top = float(max(frame["actual"].max(), frame["estimate"].max(), 1.0)) * 1.05 if len(frame) else 1.0
    fig.add_trace(go.Scatter(x=[0, top], y=[0, top], mode="lines", name="estimate = measured",
                             line=dict(color=C.COLORS["muted"], width=1, dash="dot"), hoverinfo="skip"))
    for model, g in frame.groupby("model", sort=False):
        if model == spotlight:
            continue
        fig.add_trace(go.Scatter(x=g["actual"], y=g["estimate"], mode="markers", name=model,
                                 marker=dict(size=4, color="rgba(143,163,188,0.20)"), hoverinfo="skip",
                                 showlegend=False))
    g = frame[frame.model == spotlight]
    color = C.MODEL_COLORS.get(spotlight, C.COLORS["cyan"])
    fig.add_trace(go.Scatter(
        x=g["actual"], y=g["estimate"], mode="markers", name=spotlight,
        marker=dict(size=6, color=_rgba(color, 0.75), line=dict(width=0.6, color=_rgba("#FFFFFF", 0.5))),
        customdata=g["date"].dt.strftime("%d %b %Y"),
        hovertemplate="%{customdata}<br>measured %{x:,.1f} Sm³<br>estimate %{y:,.1f} Sm³<extra></extra>"))
    fl = C.FLUIDS[fluid].lower()
    fig = _layout(fig, 400, f"Estimated daily {fl} volume (Sm³)", f"Measured daily {fl} volume (Sm³)")
    fig.update_layout(hovermode="closest", showlegend=False, margin=dict(l=70, r=20, t=20, b=50))
    fig.update_xaxes(range=[0, top])
    fig.update_yaxes(range=[0, top], scaleanchor="x", scaleratio=1)
    return fig


def response_figure(curve: pd.DataFrame, vary: str, current: float, ranges: pd.Series,
                    fluid: str, original_volume: float, current_volume: float | None = None) -> go.Figure:
    unit = C.INPUT_UNITS[vary]
    fig = go.Figure()
    fig.add_vrect(x0=ranges["P5"], x1=ranges["P95"], fillcolor="rgba(79,209,232,0.08)", line_width=0, layer="below",
                  annotation_text="middle 90 % of training days", annotation_position="top left",
                  annotation_font=dict(color=C.COLORS["muted"], size=11))
    fig.add_trace(go.Scatter(x=curve["value"], y=curve["volume"], mode="lines", name="glow", showlegend=False,
                             hoverinfo="skip", line=dict(color=_rgba(C.COLORS["cyan"], 0.25), width=10)))
    fig.add_trace(go.Scatter(x=curve["value"], y=curve["volume"], mode="lines+markers", name="Model estimate",
                             line=dict(color=C.COLORS["cyan"], width=2.6),
                             fill="tozeroy", fillcolor="rgba(79,209,232,0.07)",
                             marker=dict(size=5, color=C.COLORS["cyan"]),
                             hovertemplate=f"%{{x:.3g}} {unit}: %{{y:,.1f}} Sm³<extra></extra>"))
    fig.add_hline(y=original_volume, line=dict(color=C.COLORS["muted"], width=1, dash="dot"),
                  annotation_text="estimate with the day's own inputs", annotation_position="bottom right",
                  annotation_font=dict(color=C.COLORS["muted"], size=11))
    fig.add_vline(x=current, line=dict(color=C.COLORS["amber"], width=2),
                  annotation_text="current value", annotation_position="bottom right",
                  annotation_font=dict(color=C.COLORS["amber"]))
    if current_volume is not None:
        fig.add_trace(go.Scatter(x=[current], y=[current_volume], mode="markers", showlegend=False,
                                 marker=dict(size=16, color=_rgba(C.COLORS["amber"], 0.35),
                                             line=dict(width=2, color=C.COLORS["amber"])),
                                 hovertemplate=f"your inputs: %{{y:,.1f}} Sm³<extra></extra>"))
    fig = _layout(fig, 380, f"Estimated daily {C.FLUIDS[fluid].lower()} volume (Sm³)",
                  f"{C.INPUT_LABELS[vary]} ({unit})")
    fig.update_layout(hovermode="closest", showlegend=False)
    return fig


def importance_figure(df: pd.DataFrame, value_col: str, xtitle: str, as_percent: bool) -> go.Figure:
    d = df.sort_values(value_col)
    fmt = (lambda v: f"{v:+.0f} %") if as_percent else (lambda v: f"{100 * v:.0f} %")
    fig = go.Figure(go.Bar(x=d[value_col], y=d["input"], orientation="h", marker_color=C.COLORS["teal"],
                           text=[fmt(v) for v in d[value_col]], textposition="outside",
                           hovertemplate="%{y}: %{text}<extra></extra>"))
    fig = _layout(fig, 40 + 34 * len(d), "", xtitle)
    fig.update_layout(hovermode="closest", showlegend=False, margin=dict(l=160, r=40, t=20, b=50))
    fig.update_yaxes(rangemode=None)
    return fig
