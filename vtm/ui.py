"""HTML building blocks of the Production Intelligence Lab interface.

Visual layer only. Every function receives numbers that the scientific modules
(metrics, time_machine, model_senses) have already computed and turns them into
HTML. Nothing is estimated, scored or re-scaled for the user here, apart from
display geometry (bar widths, ring arcs, sparkline coordinates).

Animated numbers are rendered in their final, formatted form; assets/pulse.js
only counts up to them and then restores the exact text.
"""
from __future__ import annotations

import base64
import html
import math
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

ASSETS = Path(__file__).resolve().parent / "assets"

LABELS = {
    **C.INPUT_LABELS,
    "bhp": "Bottom-hole pressure",
    "bht": "Bottom-hole temperature",
    "dp_tubing": "Pressure drop in the tubing",
    "injection": "Field injection",
    "oil history (lags)": "Oil, previous 10 days",
    "water history (lags)": "Water, previous 10 days",
    "well indicator": "Well identity",
}


def load_asset(name: str) -> str:
    return (ASSETS / name).read_text(encoding="utf-8")


def esc(text) -> str:
    return html.escape(str(text), quote=True)


def fmt(v: float | None, dec: int = 1) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "n/a"
    return f"{v:,.{dec}f}"


def signed(v: float, dec: int = 1) -> str:
    s = f"{abs(v):,.{dec}f}"
    if round(v, dec) == 0:
        return f"±{s}"
    return f"+{s}" if v > 0 else f"−{s}"


def num(v: float | None, dec: int = 1, delay_ms: int = 0) -> str:
    """A number that pulse.js counts up to. The text is already the final value."""
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "<span>n/a</span>"
    return (f'<span data-count="{float(v):.6f}" data-dec="{dec}" data-delay="{int(delay_ms)}">'
            f"{fmt(v, dec)}</span>")


def dom_key(*parts) -> str:
    """Streamlit container keys become CSS classes: keep them to safe characters."""
    raw = "-".join(str(p) for p in parts)
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in raw)


# ------------------------------------------------------------------ hero
def wave_svg(history: pd.DataFrame, max_points: int = 420, width: int = 1000, height: int = 200) -> str:
    """Sparkline of a well's measured daily volume (every k-th day, no averaging).

    Training and validation days are drawn muted, test days in cyan, with the
    1 Jul 2015 freeze as a dashed line.
    """
    if history is None or history.empty:
        return ""
    h = history.sort_values("date").reset_index(drop=True)
    stride = max(1, math.ceil(len(h) / max_points))
    s = h.iloc[::stride]
    if s.index[-1] != h.index[-1]:
        s = pd.concat([s, h.iloc[[-1]]])
    t0, t1 = s.date.iloc[0], s.date.iloc[-1]
    span = max((t1 - t0).days, 1)
    top = float(np.nanmax(s.actual.to_numpy())) or 1.0
    xs = ((s.date - t0).dt.days / span * width).to_numpy()
    ys = (height - 8 - (s.actual.fillna(0).to_numpy() / top) * (height - 24))
    pts = list(zip(xs, ys))
    is_test = (s.date >= C.TEST_START).to_numpy()

    def path(points):
        return "M" + " L".join(f"{x:.1f} {y:.1f}" for x, y in points)

    def length(points):
        return sum(math.dist(a, b) for a, b in zip(points, points[1:])) + 1

    train = [p for p, t in zip(pts, is_test) if not t]
    test = [p for p, t in zip(pts, is_test) if t]
    if train and test:
        test = [train[-1]] + test
    # Streamlit's HTML sanitiser drops inline <svg>, so the sparkline is a self-contained
    # SVG image with its own animation styles (scripts never run inside it).
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %d %d" preserveAspectRatio="none">' % (width, height),
             f"<style>{WAVE_CSS}</style>",
             '<defs><linearGradient id="f" x1="0" y1="0" x2="0" y2="1">'
             '<stop offset="0" stop-color="#4FD1E8" stop-opacity="0.22"/>'
             '<stop offset="1" stop-color="#4FD1E8" stop-opacity="0"/></linearGradient></defs>']
    if len(pts) > 1:
        area = path(pts) + f" L{pts[-1][0]:.1f} {height} L{pts[0][0]:.1f} {height} Z"
        parts.append(f'<path class="pl-wave-area" d="{area}"/>')
    if len(train) > 1:
        parts.append(f'<path class="pl-wave-train" style="--len:{length(train):.0f}" d="{path(train)}"/>')
    if len(test) > 1:
        parts.append(f'<path class="pl-wave-test" style="--len:{length(test):.0f}" d="{path(test)}"/>')
    if t0 < C.TEST_START <= t1:
        xf = (C.TEST_START - t0).days / span * width
        parts.append(f'<line x1="{xf:.1f}" y1="0" x2="{xf:.1f}" y2="{height}"/>')
    parts.append("</svg>")
    svg = "".join(parts)
    uri = "data:image/svg+xml;base64," + base64.b64encode(svg.encode("utf-8")).decode("ascii")
    return uri


def wave_style(history: pd.DataFrame) -> str:
    """A <style> block that paints the sparkline behind the hero (the .pl-hero::after layer).

    Streamlit's HTML sanitiser removes inline <svg>, <img> data URIs and empty decorative
    elements, but keeps a stand-alone <style> rule, so the image is attached through CSS.
    """
    uri = wave_svg(history)
    if not uri:
        return ""
    return f"<style>.pl-hero::after{{background-image:url({uri})}}</style>"


WAVE_CSS = (
    "path{fill:none;stroke-linecap:round;stroke-linejoin:round;vector-effect:non-scaling-stroke;"
    "stroke-dasharray:var(--len) var(--len);stroke-dashoffset:var(--len);animation:d 2.8s cubic-bezier(.22,.9,.25,1) .4s forwards}"
    ".pl-wave-train{stroke:rgba(143,163,188,.6);stroke-width:1.3}"
    ".pl-wave-test{stroke:#4FD1E8;stroke-width:1.7;animation-delay:1.4s}"
    ".pl-wave-area{stroke:none;fill:url(#f);stroke-dasharray:none;opacity:0;animation:o 1.6s ease 2.4s forwards}"
    "line{stroke:#2BB3A3;stroke-width:1.4;stroke-dasharray:4 4;vector-effect:non-scaling-stroke;opacity:0;"
    "animation:o .8s ease 1.3s forwards}"
    "@keyframes d{to{stroke-dashoffset:0}}@keyframes o{to{opacity:1}}"
    "@media (prefers-reduced-motion:reduce){path{animation:none;stroke-dashoffset:0}"
    ".pl-wave-area,line{animation:none;opacity:1}}"
)


def hero_html(well: str, fluid: str, history: pd.DataFrame, files_ok: int, files_total: int) -> str:
    fl = C.FLUIDS[fluid].lower()
    first, last = history.date.min(), history.date.max()
    verified = files_ok == files_total and files_total > 0
    pkg_chip = (f'<span class="pl-chip{"" if verified else " is-bad"}"><i></i>'
                f'Export package: {files_ok} of {files_total} files match their SHA-256</span>')
    return (
        '<section class="pl-hero">'
        f'<div class="pl-wave-caption">{esc(well)} · measured daily {fl} volume<br>'
        f'{first:%b %Y} – {last:%b %Y} · <b>test days in cyan</b></div>'
        f'<div class="pl-eyebrow"><span class="pl-live"></span>{esc(C.LAB_NAME)} · Equinor Volve field</div>'
        f"<h1>{esc(C.APP_TITLE)}</h1>"
        f'<p class="pl-sub">{esc(C.APP_SUBTITLE)} Five machine-learning models estimate each day\'s oil and water '
        "volume of five producers from <b>that day's measured operating inputs</b> and the "
        "<b>previous 10 days of production</b>.</p>"
        '<div class="pl-chips">'
        '<span class="pl-chip is-cyan"><i></i>Same-day estimation, not a forecast of future days</span>'
        '<span class="pl-chip"><i></i>Models frozen on 1 Jul 2015: every later day is unseen</span>'
        '<span class="pl-chip is-amber"><i></i>Daily volumes in Sm³</span>'
        f"{pkg_chip}"
        "</div></section>"
    )


def kpi_html(summary: dict, selected_scores: pd.Series) -> str:
    sel = summary["selected_model"]
    color = C.MODEL_COLORS[sel]
    cards = [
        ("Test period", f'<div class="pl-kpi-value is-text">{summary["first_day"]:%d %b %Y} → '
                        f'{summary["last_day"]:%d %b %Y}</div>', "never seen during training"),
        ("Test days", f'<div class="pl-kpi-value">{num(summary["days"], 0)}</div>', "all calendar days, shut-ins included"),
        ("Producing / shut-in", f'<div class="pl-kpi-value">{num(summary["producing_days"], 0)} / '
                                f'{num(summary["shut_in_days"], 0)}</div>', "days with / without on-stream hours"),
        ("Selected on validation", f'<div class="pl-kpi-value is-text"><span class="pl-dot" '
                                   f'style="background:{color};color:{color}"></span>{esc(sel)}</div>',
         "chosen on Jan–Jun 2015, before any test day was scored"),
        ("Its test RMSE", f'<div class="pl-kpi-value">{num(selected_scores["RMSE (Sm³)"], 1)}'
                          '<small style="font-size:.55em;color:#8FA3BC"> Sm³</small></div>', "per well-day, all test days"),
        ("Its R² on producing days", f'<div class="pl-kpi-value">{num(selected_scores["R² producing days"], 2)}</div>',
         "on-stream hours > 0"),
    ]
    out = ['<div class="pl-kpis">']
    for i, (label, value, sub) in enumerate(cards):
        out.append(f'<div class="pl-kpi" style="--i:{i}"><div class="pl-kpi-label">{esc(label)}</div>{value}'
                   f'<div class="pl-kpi-sub">{esc(sub)}</div></div>')
    out.append("</div>")
    return "".join(out)


def section_html(kicker: str, title: str, text: str = "") -> str:
    """`text` may contain simple inline HTML written in this app (not user input)."""
    body = f"<p>{text}</p>" if text else ""
    return f'<div class="pl-section"><div class="pl-kicker">{esc(kicker)}</div><h3>{esc(title)}</h3>{body}</div>'


def note_html(text: str, amber: bool = False) -> str:
    return f'<div class="pl-note{" is-amber" if amber else ""}">{text}</div>'


# ------------------------------------------------------------------ Time Machine
def faceoff_html(scores: pd.DataFrame, spotlight: str) -> str:
    """Five model cards from metrics.model_scores; the spotlight card glows."""
    out = ['<div class="pl-faceoff">']
    for i in range(len(scores)):
        row = scores.iloc[i]
        name = row["model"]
        cls = "pl-model is-spot" if name == spotlight else "pl-model"
        badges = []
        if bool(row["selected on validation"]):
            badges.append('<span class="pl-badge">Selected on validation</span>')
        if name == spotlight:
            badges.append('<span class="pl-badge is-ghost">Spotlight</span>')
        out.append(
            f'<div class="{cls}" style="--i:{i};--mc:{C.MODEL_COLORS[name]}">'
            f'<div class="pl-model-head"><span class="pl-model-name">{esc(name)}</span>'
            f'<span class="pl-rank">#{int(row["rank by RMSE"])} RMSE</span></div>'
            f'<div class="pl-badges">{"".join(badges)}</div>'
            '<div class="pl-model-stats">'
            f'<div><div class="pl-stat-l">RMSE</div><div class="pl-stat-v">{num(row["RMSE (Sm³)"], 1)}</div></div>'
            f'<div><div class="pl-stat-l">MAE</div><div class="pl-stat-v">{num(row["MAE (Sm³)"], 1)}</div></div>'
            f'<div><div class="pl-stat-l">R² prod.</div><div class="pl-stat-v">{num(row["R² producing days"], 2)}</div></div>'
            "</div></div>")
    out.append("</div>")
    return "".join(out)


def parity_frame(estimates: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    """Measured volume next to each exported estimate, for test days only (a join, no new numbers)."""
    m = estimates.merge(history[["date", "actual"]], on="date", how="inner")
    return m[["date", "model", "actual", "estimate", "selected"]]


def pulse_day_html(snapshot: dict, fluid: str, scroll: bool = False) -> str:
    """Production Pulse day panel: measured volume first, then the five estimates, staggered."""
    fl = C.FLUIDS[fluid].lower()
    actual = snapshot["actual"]
    est = snapshot["estimates"]
    top = max([actual, *est.values()]) or 1.0
    top *= 1.08
    hrs = snapshot["hrs"]
    state = ("Shut-in day · 0 on-stream hours" if hrs == 0
             else f"Producing day · {fmt(hrs, 2)} on-stream hours")
    scroll_attr = ' data-pl-scroll="1"' if scroll else ""
    out = [f'<div class="pl-pulse"{scroll_attr}>',
           '<div class="pl-pulse-head">'
           f'<div class="pl-pulse-date">{snapshot["date"]:%A %d %B %Y}</div>'
           f'<div class="pl-pulse-state">{esc(state)}</div></div>',
           '<div class="pl-measured" style="--i:0">'
           f'<div class="pl-measured-l">Measured daily {fl} volume</div>'
           f'<div class="pl-measured-v">{num(actual, 1)}<small>Sm³</small></div></div>']
    marker = actual / top * 100
    for i, (name, v) in enumerate(est.items(), start=1):
        diff = v - actual
        cls = "is-zero" if round(diff, 1) == 0 else ("is-up" if diff > 0 else "is-down")
        badge = '<span class="pl-badge">selected</span>' if name == snapshot["selected_model"] else ""
        out.append(
            f'<div class="pl-est" style="--i:{i};--mc:{C.MODEL_COLORS[name]}">'
            f'<div class="pl-est-name"><span class="pl-dot" style="background:{C.MODEL_COLORS[name]};'
            f'color:{C.MODEL_COLORS[name]}"></span>{esc(name)}{badge}</div>'
            f'<div class="pl-track"><div class="pl-fill" style="width:{v / top * 100:.2f}%"></div>'
            f'<div class="pl-marker" style="left:{marker:.2f}%"></div></div>'
            f'<div class="pl-est-v">{num(v, 1, delay_ms=i * 140)}<small>Sm³</small></div>'
            f'<div class="pl-diff {cls}">{signed(diff)} vs measured</div></div>')
    out.append('<div class="pl-legend-mini">White tick: measured volume. Bars: each model\'s exported estimate '
               "for this test day.</div></div>")
    return "".join(out)


def gauges_html(inputs: dict, ranges: pd.DataFrame, well: str) -> str:
    """The day's operating inputs as instrument rings.

    Hours are drawn on 0–24 h and choke opening on 0–100 %. The other rings show where
    the value lies inside the well's training range (min to max of producing training days).
    """
    out = ['<div class="pl-gauges">']
    for i, k in enumerate(C.SLIDER_INPUTS):
        v = inputs.get(k)
        unit = C.INPUT_UNITS[k]
        if k == "hrs":
            frac, scale = (v or 0) / 24, "of 24 h"
        elif k == "choke":
            frac, scale = (v or 0) / 100, "opening"
        else:
            lo, hi = float(ranges.loc[k, "min"]), float(ranges.loc[k, "max"])
            frac = ((v - lo) / (hi - lo)) if (v is not None and hi > lo) else 0
            if v is not None and v < lo:
                scale = f"below every {well} training day"
            elif v is not None and v > hi:
                scale = f"above every {well} training day"
            else:
                scale = f"position in {well} training range"
        frac = min(max(frac, 0.0), 1.0)
        val = "missing" if v is None else f"{fmt(v, 2 if k == 'hrs' else 1)} {unit}"
        out.append(
            f'<div class="pl-gauge" style="--i:{i}">'
            f'<div class="pl-ring" style="--p:{frac * 100:.1f}" aria-hidden="true"></div>'
            f'<div class="pl-gauge-v">{esc(val)}</div>'
            f'<div class="pl-gauge-l">{esc(C.INPUT_LABELS[k])}<br>{esc(scale)}</div></div>')
    out.append("</div>")
    return "".join(out)


# ------------------------------------------------------------------ Model Senses
def worst_level(warnings: list[dict]) -> str:
    rank = {"error": 3, "warning": 2, "info": 1}
    worst = max((rank[w["level"]] for w in warnings), default=0)
    return {0: "ok", 1: "info", 2: "warning", 3: "error"}[worst]


LAMP_TEXT = {
    "ok": "Range monitor: no warnings for these inputs.",
    "info": "Range monitor: see the notes below.",
    "warning": "Range monitor: caution, the inputs leave the region the model learned from.",
    "error": "Range monitor: an input is outside physical limits.",
}


def lamp_html(level: str) -> str:
    return f'<div class="pl-lamp is-{level}"><i></i><span>{esc(LAMP_TEXT[level])}</span></div>'


def before_after_html(reported: float, before: float, after: float, changed: bool, level: str) -> str:
    diff = after - before
    if not changed:
        arrow_cls, delta = "is-same", '<span class="pl-delta is-same">no change yet</span>'
    else:
        d_cls = "is-same" if round(diff, 1) == 0 else ("is-up" if diff > 0 else "is-down")
        arrow_cls = ""
        delta = f'<span class="pl-delta {d_cls}">{signed(diff)} Sm³</span>'
    after_cls = "pl-read is-after"
    if changed:
        after_cls += " is-changed"
    if level in ("warning", "error"):
        after_cls += " is-uncertain"
    return (
        '<div class="pl-ba">'
        '<div class="pl-read is-before"><div class="pl-read-l">Before · model, day\'s own inputs</div>'
        f'<div class="pl-read-v">{num(before, 1)}<small>Sm³</small></div>'
        '<div class="pl-read-s">combined Random Forest</div></div>'
        f'<div class="pl-arrow {arrow_cls}"><div class="pl-arrow-line"></div>{delta}</div>'
        f'<div class="{after_cls}"><div class="pl-read-l">After · model, your inputs</div>'
        f'<div class="pl-read-v">{num(after, 1)}<small>Sm³</small></div>'
        '<div class="pl-read-s">the model\'s response, not the well\'s</div></div>'
        "</div>"
        f'<div class="pl-measured-line">Measured that day: <b>{fmt(reported, 1)} Sm³</b></div>'
    )


def changed_chip(key: str, before: float, after: float) -> str:
    u = C.INPUT_UNITS[key]
    return f'<div class="pl-changed">changed: {fmt(before, 2)} → {fmt(after, 2)} {esc(u)}</div>'


def range_hint(well: str, r: pd.Series, unit: str) -> str:
    return (f'<div class="pl-range">{esc(well)} training days: {r["min"]:.3g}–{r["max"]:.3g} {esc(unit)}'
            f' · middle 90 %: {r["P5"]:.3g}–{r["P95"]:.3g}</div>')


def importance_html(df: pd.DataFrame, value_col: str, as_percent: bool, color: str) -> str:
    """Animated horizontal bars of an importance table (values as given, sorted high to low)."""
    d = df.sort_values(value_col, ascending=False).reset_index(drop=True)
    vals = d[value_col].astype(float).to_numpy()
    neg = max(0.0, -float(vals.min())) if len(vals) else 0.0
    pos = max(0.0, float(vals.max())) if len(vals) else 0.0
    total = (neg + pos) or 1.0
    zero = neg / total * 100
    out = []
    for i, (name, v) in enumerate(zip(d["input"], vals)):
        w = abs(v) / total * 100
        left = zero if v >= 0 else zero - w
        text = f"{v:+.0f} %" if as_percent else f"{100 * v:.0f} %"
        label = LABELS.get(name, name)
        code = f"<small>{esc(name)}</small>" if label != name else ""
        zline = f'<div class="pl-bar-z" style="left:{zero:.2f}%"></div>' if neg > 0 else ""
        out.append(
            f'<div class="pl-bar" style="--i:{i};--bc:{color}"><div class="pl-bar-l" title="{esc(name)}">'
            f"{esc(label)}{code}</div>"
            f'<div class="pl-bar-t">{zline}<div class="pl-bar-f {"is-neg" if v < 0 else "is-pos"}" '
            f'style="left:{left:.2f}%;width:{w:.2f}%"></div></div>'
            f'<div class="pl-bar-v">{text}</div></div>')
    return "".join(out)


def importance_card(kind: str, tag: str, title: str, how: str, bars: str) -> str:
    return (f'<div class="pl-imp-card is-{kind}"><span class="pl-imp-tag">{esc(tag)}</span>'
            f'<div class="pl-imp-title">{esc(title)}</div><div class="pl-imp-how">{how}</div>{bars}</div>')
